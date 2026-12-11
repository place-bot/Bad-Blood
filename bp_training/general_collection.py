"""Train a participant-balanced general bundle using nested leave-one-participant-out selection."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from bp_runtime.release import BundlePredictor, sha256
from .collected_finetune import export
from .io import atomic_json
from .pooled_recordings import load


def balanced_weights(people, records):
    # Equal mass per participant, then per recording, then per usable window.
    weights = np.empty(len(people))
    for person in np.unique(people):
        mask = people == person
        ids, inverse, counts = np.unique(records[mask], return_inverse=True, return_counts=True)
        weights[mask] = 1 / (len(ids) * counts[inverse])
    return weights / weights.sum()


def run(base, paths, dest):
    exclusions = []
    groups, raw = load(paths, exclusions)
    xs, ys, people, records = [], [], [], []
    keys = sorted(groups)
    for index, key in enumerate(keys):
        rows = groups[key]
        labels = np.stack([r[2] for r in rows])
        if np.any(labels != labels[0]):
            raise ValueError(f"Inconsistent reference in {key}")
        with torch.inference_mode():
            waves = torch.from_numpy(np.stack([r[1] for r in rows]))
            hidden = base.model.head[:-1](base.model.body(waves))
        xs.extend(hidden.numpy())
        ys.extend(labels)
        person = "S019-S020-S021" if key[0] in {"S019", "S020", "S021"} else key[0]
        people.extend([person] * len(rows))
        records.extend([index] * len(rows))
    x, y = np.asarray(xs, dtype=float), np.asarray(ys)
    people, records = np.array(people), np.array(records)
    base_layer = base.model.head[-1]
    prior = base_layer.weight.detach().numpy().T * base.scale
    offset = base_layer.bias.detach().numpy() * base.scale + base.center
    # Vary regularization strength and how much of the original waveform response to retain.
    configs = [(penalty, fraction) for penalty in (0.001, 0.01, 0.1, 1., 10.)
               for fraction in (0., 0.5, 1.)]

    def fit(mask, config):
        penalty, fraction = config
        w = balanced_weights(people[mask], records[mask])
        mx, my = w @ x[mask], w @ y[mask]
        xc = x[mask] - mx
        anchor = prior * fraction
        delta = np.linalg.solve((xc.T * w) @ xc + penalty * np.eye(x.shape[1]),
                                (xc.T * w) @ (y[mask] - my - xc @ anchor))
        return anchor + delta, my - mx @ (anchor + delta)

    def select(mask):
        losses = np.zeros((len(configs), 2))
        for person in np.unique(people[mask]):
            test = mask & (people == person)
            w = balanced_weights(people[test], records[test])
            for i, config in enumerate(configs):
                slope, bias = fit(mask & ~test, config)
                losses[i] += w @ abs(x[test] @ slope + bias - y[test])
        return configs[losses.mean(axis=1).argmin()]

    pred = {k: np.empty_like(y) for k in ("fine_tuned", "parent", "cuff_mean")}
    folds = {}
    for person in np.unique(people):
        test = people == person
        config = select(~test)
        slope, bias = fit(~test, config)
        pred["fine_tuned"][test] = x[test] @ slope + bias
        pred["parent"][test] = x[test] @ prior + offset
        pred["cuff_mean"][test] = balanced_weights(people[~test], records[~test]) @ y[~test]
        folds[str(person)] = config
    all_rows = np.ones(len(y), dtype=bool)
    config = select(all_rows)
    slope, bias = fit(all_rows, config)
    window_mae, recording_mae = {}, {}
    for name, predictions in pred.items():
        residual = predictions - y
        window_mae[name] = (balanced_weights(people, records) @ abs(residual)).tolist()
        event_errors = np.stack([abs(residual[records == i].mean(0)) for i in range(len(keys))])
        owners = np.array([people[records == i][0] for i in range(len(keys))])
        recording_mae[name] = (balanced_weights(owners, np.arange(len(keys))) @ event_errors).tolist()
    training = dict(base_id=base.bundle_id, base_manifest_sha256=sha256(base.root / "manifest.json"),
                    method="participant-balanced ridge head; penalty and parent weight fraction selected by grouped CV",
                    penalty=config[0], parent_weight_fraction=config[1], input="assumed raw125",
                    inputs={p.stem: sha256(p) for p in paths}, trainer_sha256=sha256(__file__),
                    windows=len(x), cuff_groups=len(keys), participant_groups=len(folds),
                    identity_assumption="S019/S020/S021 grouped together; other IDs treated as distinct")
    export(base, dest, x, y, training,
           head=(slope / base.scale, (bias - base.center) / base.scale))
    candidate = BundlePredictor(dest)
    actual = np.concatenate([candidate.predict(raw[k], "raw125") for k in keys])
    np.testing.assert_allclose(actual, x @ slope + bias, rtol=0, atol=0.001)
    atomic_json(dest / "report.json", dict(bundle_id=candidate.bundle_id, training=training,
                targets=["SBP", "DBP"], units="mmHg", evaluation="nested leave-one-participant-group-out",
                selection_metric="participant-balanced window MAE, averaged over both targets",
                window_mae=window_mae, recording_mae=recording_mae, exclusions=exclusions,
                fold_penalty_and_parent_fraction=folds))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=args.output.parent) as temp:
        bundle = Path(temp) / "bundle"
        run(BundlePredictor(args.base), sorted(args.data.glob("S*.csv")), bundle)
        bundle.rename(args.output)
