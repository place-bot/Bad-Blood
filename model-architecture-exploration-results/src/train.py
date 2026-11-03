"""Train the selected CNN+SE or its PairSE initializer on prepared large datasets.

New configurable CRC entry point; architectures and adaptation core are the
published Oct 15 implementation. Training never evaluates the test split.
"""
import argparse
import contextlib
import copy
import fcntl
import json
import os
from pathlib import Path
import platform
import random
import signal
import sys
import time

import numpy as np
import torch

from data_io import Split, development, digest, read_manifest
from modality_se.model import ModalitySE
from paired_se.model import PairSE
from shared.metrics import quick_score, summarize

HERE = Path(__file__).resolve().parent


def json_write(path, value):
    tmp = Path(str(path) + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    os.replace(tmp, path)


def save(path, value):
    tmp = Path(str(path) + '.tmp')
    torch.save(value, tmp)
    os.replace(tmp, path)


def cpu(value):
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: cpu(v) for k, v in value.items()}
    if isinstance(value, list):
        return [cpu(v) for v in value]
    if isinstance(value, tuple):
        return tuple(cpu(v) for v in value)
    return value


def device_for(name):
    device = torch.device(name)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable; request a GPU allocation first')
    if device.type not in ('cpu', 'cuda'):
        raise ValueError('This CRC entry point supports cpu or cuda')
    return device


@contextlib.contextmanager
def writer(output):
    output.mkdir(parents=True, exist_ok=True)
    with (output / '.writer.lock').open('a') as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('Another process owns this run directory')
        yield


def tensor(array, device):
    return torch.from_numpy(np.array(array, dtype=np.float32, copy=True)).to(device)


def encode_cache(pair, part, directory, device):
    """N x 48 and N x 2 disk caches; raw waveform corpus never loads into RAM."""
    hpath, ppath = directory / 'features.npy', directory / 'population_predictions.npy'
    if (directory / 'complete.json').exists():
        stamp = json.loads((directory / 'complete.json').read_text())
        if stamp != {'features': digest(hpath), 'predictions': digest(ppath)}:
            raise ValueError('Modified feature cache')
        return np.load(hpath, mmap_mode='r'), np.load(ppath, mmap_mode='r')
    directory.mkdir(parents=True, exist_ok=True)
    h = np.lib.format.open_memmap(hpath, mode='w+', dtype='float32', shape=(len(part), 48))
    p = np.lib.format.open_memmap(ppath, mode='w+', dtype='float32', shape=(len(part), 2))
    pair.eval()
    with torch.inference_mode():
        for start in range(0, len(part), 512):
            rows = np.arange(start, min(start+512, len(part)))
            hh, pp = pair.encode(tensor(part.waves(rows), device))
            h[rows], p[rows] = hh.cpu().numpy(), pp.cpu().numpy()
            if start % 51200 == 0:
                print(json.dumps(dict(stage='cache', rows=start, total=len(part))), flush=True)
    h.flush(); p.flush()
    json_write(directory / 'complete.json', {'features': digest(hpath), 'predictions': digest(ppath)})
    return h, p


def feature_stats(h):
    total, squares = np.zeros(48), np.zeros(48)
    for i in range(0, len(h), 8192):
        x = np.asarray(h[i:i+8192], dtype=np.float64)
        total += x.sum(0); squares += (x*x).sum(0)
    center = total / len(h)
    return center.astype('float32'), np.maximum(np.sqrt(np.maximum(squares/len(h)-center**2, 0)), .01).astype('float32')


def forward_pair(model, cache, y, q, r, center, scale, device):
    h, p = cache
    return model.from_features(*[tensor(a, device) for a in
        (h[q], p[q], h[r], p[r], (y[r]-center)/scale)])


def validation(model, part, center, scale, device, cache=None, refs=None):
    predictions = []
    model.eval()
    with torch.inference_mode():
        for begin in range(0, len(part), 2048 if cache is not None else 512):
            q = np.arange(begin, min(begin+(2048 if cache is not None else 512), len(part)))
            z = (model(tensor(part.waves(q), device)) if cache is None else
                 forward_pair(model, cache, part.y, q, refs[q], center, scale, device))
            predictions.append(z.cpu().numpy()*scale+center)
    pred = np.concatenate(predictions)
    return quick_score(part.y, pred, part.ids), pred


def run(args):
    device = device_for(args.device)
    torch.set_num_threads(args.threads)
    config = json.loads(args.config.read_text())
    if set(config) != {'modality', 'population', 'pair'} or config['modality'] not in ('ppg', 'dual'):
        raise ValueError('Use a supplied ppg/dual config')
    modality, settings = config['modality'], config[args.stage]
    allowed = ({'lr','weight_decay','batch_size','noise_sd','clip_norm','max_epochs','patience','scheduler_factor','scheduler_patience'}
               if args.stage == 'population' else {'lr','batch_size','clip_norm','max_epochs','patience'})
    if set(settings) != allowed:
        raise ValueError('Unrecognized or missing training settings')
    if any(settings[k] <= 0 for k in ('lr','batch_size','clip_norm','max_epochs','patience')):
        raise ValueError('Training settings must be positive')
    if args.stage == 'pair' and args.population is None:
        raise ValueError('pair stage needs --population pointing to its population best.pt')
    parts, fingerprint = development(args.manifest, modality)
    train, val = parts['train'], parts['validation']
    print(json.dumps({'stage':'data_validated', 'windows':{r:len(p) for r,p in parts.items()},
                      'people':{r:len(p.people) for r,p in parts.items()}}), flush=True)
    env = dict(python=platform.python_version(), torch=str(torch.__version__), numpy=np.__version__,
               device=str(device), gpu=torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
               cuda=torch.version.cuda, threads=args.threads)
    record = dict(stage=args.stage, config=config, seed=args.seed, files=fingerprint,
                  manifest=json.loads(args.manifest.read_text()), environment=env,
                  source={str(p.relative_to(HERE)):digest(p) for p in sorted(HERE.rglob('*.py'))},
                  population_sha256=digest(args.population) if args.population else None)
    out = args.output.resolve()
    with writer(out):
        existing = out / 'run.json'
        if existing.exists():
            if not args.resume:
                raise FileExistsError('Run exists; use --resume with identical data/config')
            if json.loads(existing.read_text()) != record:
                raise ValueError('Resume requires identical data, code, settings and environment')
            if (out / 'complete.json').exists():
                result = json.loads((out / 'complete.json').read_text())
                if result['checkpoint_sha256'] != digest(out / 'best.pt'):
                    raise ValueError('Modified completed checkpoint')
                return result
        elif args.resume:
            raise FileNotFoundError('Nothing to resume')
        else:
            if set(p.name for p in out.iterdir()) != {'.writer.lock'}:
                raise FileExistsError('Output must be a new run directory')
            json_write(existing, record)
        random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
        if device.type == 'cuda':
            torch.cuda.manual_seed_all(args.seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        center = train.y.mean(0, dtype=np.float64).astype('float32')
        scale = train.y.std(0, dtype=np.float64).astype('float32')
        if np.any(scale <= 0):
            raise ValueError('Both training targets need nonzero variance')
        base = ModalitySE(modality).to(device)
        caches, valrefs, scheduler = {}, None, None
        if args.stage == 'population':
            model = base
            optimizer = torch.optim.AdamW(model.parameters(), lr=settings['lr'], weight_decay=settings['weight_decay'])
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=settings['scheduler_factor'], patience=settings['scheduler_patience'])
        else:
            original = torch.load(args.population, map_location='cpu', weights_only=False)
            if original['kind'] != 'population' or original['modality'] != modality:
                raise ValueError('Wrong population checkpoint kind/modality')
            if original.get('data_files') != fingerprint:
                raise ValueError('Pair initialization must use the same source development data as its population model')
            center, scale = np.array(original['center'], np.float32), np.array(original['scale'], np.float32)
            base.load_state_dict(original['state_dict'], strict=True)
            model = PairSE(base).to(device).eval()
            for p in model.encoder.parameters():
                p.requires_grad_(False)
            for role, part in parts.items():
                part.references(args.seed)  # Validate >=2 records before the expensive cache pass.
                caches[role] = encode_cache(model, part, out/'cache'/role, device)
            fc, fs = feature_stats(caches['train'][0])
            model.feature_center.copy_(tensor(fc, device)); model.feature_scale.copy_(tensor(fs, device))
            optimizer = torch.optim.Adam(model.change.parameters(), lr=settings['lr'])
            valrefs = val.references(args.seed+10000)
        epoch, best, stale, history, best_export = 0, float('inf'), 0, [], None
        if args.resume and (out / 'last.pt').exists():
            state = torch.load(out/'last.pt', map_location='cpu', weights_only=False)
            model.load_state_dict(state['state_dict'], strict=True)
            optimizer.load_state_dict(state['optimizer'])
            if scheduler:
                scheduler.load_state_dict(state['scheduler'])
            epoch, best, stale = state['epoch'], state['best'], state['stale']
            history, best_export = state['history'], state['best_export']
            random.setstate(state['python_rng']); np.random.set_state(state['numpy_rng'])
            torch.set_rng_state(state['torch_rng'])
            if device.type == 'cuda':
                torch.cuda.set_rng_state_all(state['cuda_rng'])
            save(out/'best.pt', best_export)
        stop = {'requested':False}
        def request_stop(signum, frame):
            stop['requested'] = True
        old_handlers = {sig:signal.signal(sig, request_stop) for sig in (signal.SIGINT, signal.SIGTERM)}
        try:
            while epoch < settings['max_epochs'] and stale < settings['patience']:
                tick = time.perf_counter()
                epoch += 1
                model.train() if args.stage == 'population' else model.eval()
                order = np.random.default_rng(args.seed+epoch).permutation(len(train))
                refs = train.references(args.seed+epoch*1000) if caches else None
                loss_sum = torch.zeros((), device=device)
                c, s = tensor(center, device), tensor(scale, device)
                for begin in range(0, len(order), settings['batch_size']):
                    if stop['requested']:
                        return {'status':'interrupted', 'resume_from_epoch':epoch-1}
                    q = order[begin:begin+settings['batch_size']]
                    optimizer.zero_grad(set_to_none=True)
                    if caches:
                        z = forward_pair(model, caches['train'], train.y, q, refs[q], center, scale, device)
                    else:
                        x = tensor(train.waves(q), device)
                        z = model(x + torch.randn_like(x)*settings['noise_sd'])
                    loss = torch.nn.functional.mse_loss(z, (tensor(train.y[q], device)-c)/s)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], settings['clip_norm'], error_if_nonfinite=True)
                    optimizer.step()
                    loss_sum += loss.detach()*len(q)
                score, _ = validation(model, val, center, scale, device, caches.get('validation'), valrefs)
                value = float(np.mean(score['macro_mae']))
                if not np.isfinite(value) or not torch.isfinite(loss_sum):
                    raise FloatingPointError('Nonfinite train/validation metrics')
                if scheduler:
                    scheduler.step(value)
                improved = value < best
                best, stale = (value, 0) if improved else (best, stale+1)
                row = dict(epoch=epoch, train_normalized_mse=float(loss_sum.cpu())/len(train),
                           validation=score, seconds=time.perf_counter()-tick, lr=optimizer.param_groups[0]['lr'])
                history.append(row)
                if improved:
                    best_export = dict(kind='population' if not caches else 'pair_source',
                        modality=modality, seed=args.seed, epoch=epoch, state_dict=cpu(model.state_dict()),
                        center=center.tolist(), scale=scale.tolist(), validation=score,
                        data_files=fingerprint, development_subjects=sorted(set(train.people)|set(val.people)),
                        test_used=False)
                state = dict(state_dict=cpu(model.state_dict()), optimizer=cpu(optimizer.state_dict()),
                    scheduler=scheduler.state_dict() if scheduler else None, epoch=epoch, best=best, stale=stale,
                    history=history, best_export=best_export, python_rng=random.getstate(),
                    numpy_rng=np.random.get_state(), torch_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state_all() if device.type == 'cuda' else None)
                save(out/'last.pt', state)  # Authoritative epoch transaction; best can be recovered.
                save(out/'best.pt', best_export)
                json_write(out/'history.json', history)
                print(json.dumps(row), flush=True)
                if args.stop_after_epoch and epoch >= args.stop_after_epoch:
                    return {'status':'stopped_at_epoch_boundary', 'epoch':epoch}
            result = dict(status='complete', stage=args.stage, modality=modality, seed=args.seed,
                          epochs=epoch, selected_epoch=best_export['epoch'], validation_macro_mae=best,
                          checkpoint_sha256=digest(out/'best.pt'), test_used=False)
            json_write(out/'complete.json', result)
            return result
        finally:
            for sig, handler in old_handlers.items():
                signal.signal(sig, handler)


def evaluate(args):
    from predict import load_model
    device = device_for(args.device)
    model, saved = load_model(args.checkpoint, device)
    if saved['kind'] != 'population':
        raise ValueError('Use personal predict + score for personalized endpoint models')
    part = Split(args.manifest, args.split, saved['modality'])
    if args.split == 'test':
        if 'development_subjects' not in saved:
            raise ValueError('Historical weights: use their archived evaluation; new-test evaluation requires a recorded source cohort')
        if set(part.people) & set(saved['development_subjects']):
            raise ValueError('Test participants overlap source train/validation')
    args.output.mkdir(parents=True, exist_ok=False)
    _, pred = validation(model, part, np.array(saved['center'], np.float32), np.array(saved['scale'], np.float32), device)
    np.savez(args.output/'predictions.npz', y=part.y, pred=pred, subjects=part.ids)
    json_write(args.output/'metrics.json', summarize(part.y, pred, part.ids))
    json_write(args.output/'provenance.json', dict(checkpoint_sha256=digest(args.checkpoint), split=args.split, files=part.files))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    t = sub.add_parser('train')
    t.add_argument('--stage', choices=('population','pair'), required=True)
    t.add_argument('--manifest', type=Path, required=True)
    t.add_argument('--config', type=Path, required=True)
    t.add_argument('--population', type=Path)
    t.add_argument('--output', type=Path, required=True)
    t.add_argument('--seed', type=int, default=42)
    t.add_argument('--device', default='cuda')
    t.add_argument('--threads', type=int, default=4)
    t.add_argument('--resume', action='store_true')
    t.add_argument('--stop-after-epoch', type=int, help='Checkpoint-boundary interruption for a resume check')
    e = sub.add_parser('evaluate')
    e.add_argument('--manifest', type=Path, required=True)
    e.add_argument('--checkpoint', type=Path, required=True)
    e.add_argument('--output', type=Path, required=True)
    e.add_argument('--split', choices=('validation','test'), default='test')
    e.add_argument('--device', default='cuda')
    args = p.parse_args()
    if args.command == 'train':
        print(json.dumps(run(args)), flush=True)
    else:
        evaluate(args)


if __name__ == '__main__':
    main()
