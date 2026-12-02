"""Bounded compact-model optimization for six-event personal adaptation.

All partitions remain development: legacy validation people previously affected
the warm-start checkpoints. No chronology or independent test claim is made.
"""

import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from bp_runtime.adaptation import (forward_features, differentiable_adaptation,
                                   fit_residual_head, apply_residual_head)
from bp_runtime.models import make_model
from .checkpoint import save_checkpoint
from .config import Config
from .data import validate_manifest
from .evaluate import completed_checkpoint
from .io import atomic_json, code_provenance, object_hash, digest
from .trainer import external_output, select_device


SEEDS = (20260923, 20260924, 20260925)
SETTINGS = ([{"method": "offset", "shrinkage_events": s, "ridge_lambda": None} for s in (0., 1., 3., 10.)] +
            [{"method": "ridge", "shrinkage_events": s, "ridge_lambda": r}
             for s in (0., 3.) for r in (.01, .1, 1., 10.)])


def development_groups(subjects, rows):
    people = np.unique(subjects[rows])
    if len(people) < 4:
        raise ValueError("At least four development validation people required")
    order = np.random.default_rng(20261103).permutation(people)
    return sorted(order[:len(order)//2].tolist()), sorted(order[len(order)//2:].tolist())


def extract(model, waves, rows, center, scale, device):
    model.eval()
    predictions, features = [], []
    with torch.inference_mode():
        for start in range(0, len(rows), 256):
            x = torch.from_numpy(np.array(waves[rows[start:start+256]], copy=True)).to(device)
            p, z = forward_features(model, x)
            predictions.append(p.cpu().numpy() * scale + center)
            features.append(z.cpu().numpy())
    return np.concatenate(predictions), np.concatenate(features)


def episode_scores(labels, predictions, features, subjects, settings=SETTINGS, repeats=20,
                   support_noise=0.):
    """Same six support rows and query pool for every condition; query labels only score."""
    people = np.unique(subjects)
    scores = np.zeros((len(settings), len(people), 2), dtype=np.float64)
    baseline = np.zeros((len(people), 2), dtype=np.float64)
    rng = np.random.default_rng(20261104)
    noise_rng = np.random.default_rng(20261105)
    for j, person in enumerate(people):
        indices = np.flatnonzero(subjects == person)
        if len(indices) <= 6:
            raise ValueError("Each person needs more than six windows")
        for _ in range(repeats):
            order = rng.permutation(indices)
            support, query = order[:6], order[6:]
            ys = labels[support].astype(np.float64) + noise_rng.normal(0, support_noise, (6, 2))
            yp, zp = predictions[support], features[support]
            baseline[j] += np.abs(labels[query] - ys.mean(0)).mean(0) / repeats
            for i, setting in enumerate(settings):
                if setting["method"] == "offset":
                    correction = (ys - yp).sum(0) / (6 + setting["shrinkage_events"])
                    pred = predictions[query] + correction
                else:
                    head = fit_residual_head(zp, ys, yp, setting["ridge_lambda"], setting["shrinkage_events"])
                    pred = apply_residual_head(features[query], predictions[query], head)
                scores[i, j] += np.abs(labels[query] - pred).mean(0) / repeats
    return scores, baseline, people


def train_adaptive(cp, audit, tune_people, output, method, device, epochs=8):
    output.mkdir()
    seed = cp["config"]["seed"]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = make_model("v1").to(device)
    model.load_state_dict(cp["model"])
    # Small enrollment batches must not update population BatchNorm statistics.
    model.eval()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-3)
    waves = np.load(audit["manifest"]["files"]["waves"]["path"], mmap_mode="r")
    center, scale = np.array(cp["center"], dtype=np.float32), np.array(cp["scale"], dtype=np.float32)
    center_t, scale_t = torch.tensor(center, device=device), torch.tensor(scale, device=device)
    train_rows = audit["indices"]["train"]
    rows_by_person = [train_rows[audit["subjects"][train_rows] == p] for p in np.unique(audit["subjects"][train_rows])]
    if any(len(r) < 18 for r in rows_by_person):
        raise ValueError("Training episodes require 18 disjoint windows per person")
    tune_rows = audit["indices"]["validation"][np.isin(audit["subjects"][audit["indices"]["validation"]], tune_people)]
    setting = {"method": method, "shrinkage_events": 3., "ridge_lambda": .1 if method == "ridge" else None}
    protocol = {"method": "episodic_" + method, "warm_start_checkpoint": cp["fingerprint"],
                "epochs": epochs, "learning_rate": 1e-4, "weight_decay": 1e-3, "support": 6,
                "query": 12, "people_per_batch": 8, "population_loss_weight": .25,
                "batchnorm": "frozen", "dropout": "disabled", "loss": "smooth_l1_mmHg_beta5_div20",
                "support_noise_sd_mmHg": 3., "selection_setting": setting,
                "selection_people_sha256": object_hash(tune_people),
                "chronology": "random_disjoint_windows_only"}
    code = code_provenance()
    fingerprint = object_hash({"protocol": protocol, "seed": seed, "dataset": audit["hash"], "code": code})
    atomic_json(output / "adaptation_training.json", protocol)
    atomic_json(output / "dataset.json", audit["manifest"])
    atomic_json(output / "status.json", {"state": "running", "fingerprint": fingerprint})
    best, best_epoch, stale, history = float("inf"), 0, 0, []
    for epoch in range(epochs + 1):
        start = time.perf_counter()
        losses = []
        if epoch:
            for start_person in range(0, len(rows_by_person), 8):
                # Shuffle people once per epoch, and draw distinct support/query windows.
                batch_people = person_order[start_person:start_person+8]
                rows = np.stack([rng.choice(rows_by_person[j], 18, replace=False) for j in batch_people])
                x = torch.from_numpy(np.array(waves[rows.reshape(-1)], copy=True)).to(device)
                y = torch.tensor(audit["labels"][rows], device=device)
                raw, z = forward_features(model, x)
                p = (raw * scale_t + center_t).reshape(len(rows), 18, 2)
                z = z.reshape(len(rows), 18, -1)
                support_labels = y[:, :6] + torch.randn_like(y[:, :6]) * 3.
                correction = differentiable_adaptation(z[:, :6], support_labels-p[:, :6], z[:, 6:],
                                                        setting["ridge_lambda"], 3.)
                personal_loss = F.smooth_l1_loss(p[:, 6:] + correction, y[:, 6:], beta=5.) / 20.
                population_loss = F.smooth_l1_loss(p, y, beta=5.) / 20.
                loss = personal_loss + .25 * population_loss
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
                optimizer.step()
                losses.append(float(loss.detach()))
        p, z = extract(model, waves, tune_rows, center, scale, device)
        scores, _, _ = episode_scores(audit["labels"][tune_rows], p, z, audit["subjects"][tune_rows],
                                      settings=[setting], repeats=3)
        score = float(scores.mean())
        if not np.isfinite(score):
            raise FloatingPointError("Nonfinite adaptation validation score")
        if score < best:
            best, best_epoch, stale = score, epoch, 0
            selected = {**cp, "fingerprint": fingerprint, "model": {k: v.detach().cpu().clone()
                        for k, v in model.state_dict().items()}, "code": code,
                        "selected_epoch": epoch, "adaptation_training": protocol}
            # Do not retain warm-start optimizer/RNG/history as if they described this training.
            selected = {k: selected[k] for k in ("schema", "fingerprint", "config", "dataset_hash", "code",
                        "selected_epoch", "adaptation_training", "model", "center", "scale")}
            save_checkpoint(output / "best.pt", selected)
        else:
            stale += 1
        history.append({"epoch": epoch, "personal_tune_mae": score,
                        "train_loss": float(np.mean(losses)) if losses else None,
                        "seconds": time.perf_counter()-start})
        atomic_json(output / "history.json", history)
        print(f"{method} seed={seed} epoch={epoch} tune_personal_MAE={score:.4f}", flush=True)
        if stale >= 3:
            break
        person_order = rng.permutation(len(rows_by_person))
    atomic_json(output / "status.json", {"state": "completed", "fingerprint": fingerprint,
                                          "best_epoch": best_epoch})
    return completed_checkpoint(output)


def optimize_personal(runs, output, device="cuda", epochs=8, repeats=20):
    output = external_output(output)
    if type(epochs) is not int or not 1 <= epochs <= 64 or type(repeats) is not int or repeats < 1:
        raise ValueError("Require 1–64 epochs and a positive repeat count")
    if output.exists():
        raise FileExistsError(output)
    cps = [completed_checkpoint(r) for r in runs]
    if sorted(c["config"]["seed"] for c in cps) != list(SEEDS):
        raise ValueError("Exactly the three original A seeds are required")
    for c in cps:
        if (c["config"]["architecture"] != "v1" or c["config"]["loss"] != "standardized_mse" or
                c["config"]["balancing"] or c["dataset_hash"] != cps[0]["dataset_hash"]):
            raise ValueError("Expected matching compact A population checkpoints")
    audit = validate_manifest(Path(runs[0]) / "dataset.json")
    if audit["hash"] != cps[0]["dataset_hash"]:
        raise ValueError("Training manifest differs")
    tune, check = development_groups(audit["subjects"], audit["indices"]["validation"])
    device = select_device(Config(device=device, threads=4))
    output.mkdir(mode=0o700, parents=True)
    protocol = {"schema": "bp_personal_optimization_v1", "settings": SETTINGS, "epochs": epochs,
                "repeats": repeats, "training_seeds": list(SEEDS), "dataset_hash": audit["hash"],
                "development_tune_people": tune, "development_check_people": check,
                "promotion_gate": "5% paired combined improvement, CI upper below zero, neither target worsens >5%",
                "support": 6, "support_noise_stress_sd_mmHg": 3.,
                "selection": "Tune group only; select all-seed mean, then check one locked candidate",
                "limits": ["Random windows, not later visits; arterial labels, not cuff enrollment.",
                           "Both groups previously influenced warm-start checkpoint selection: development only.",
                           "Independent official tests and new-person sensor data are not used."],
                "source": code_provenance(),
                "warm_starts": [{"path": str(Path(r).resolve()), "sha256": digest(Path(r)/"best.pt")} for r in runs]}
    atomic_json(output / "protocol.json", protocol)
    atomic_json(output / "status.json", {"state": "running"})
    try:
        rows = audit["indices"]["validation"]
        waves = np.load(audit["manifest"]["files"]["waves"]["path"], mmap_mode="r")
        all_scores, noisy_scores, paths = {}, {}, {}
        people = np.unique(audit["subjects"][rows])
        for cp in sorted(cps, key=lambda c: c["config"]["seed"]):
            seed = cp["config"]["seed"]
            for arm in ("population", "offset", "ridge"):
                path = output / f"{arm}-{seed}"
                if arm == "population":
                    selected = cp
                    source_run = next(Path(r) for r, c in zip(runs, cps) if c["config"]["seed"] == seed)
                    path.mkdir()
                else:
                    selected = train_adaptive(cp, audit, tune, path, arm, device, epochs)
                    source_run = path
                model = make_model("v1").to(device)
                model.load_state_dict(selected["model"])
                p, z = extract(model, waves, rows, np.array(cp["center"], dtype=np.float32),
                               np.array(cp["scale"], dtype=np.float32), device)
                np.savez(path / "features.npz", rows=rows, predictions=p, features=z,
                         labels=audit["labels"][rows], subjects=audit["subjects"][rows])
                scores, baseline, found = episode_scores(audit["labels"][rows], p, z, audit["subjects"][rows], repeats=repeats)
                stress, _, _ = episode_scores(audit["labels"][rows], p, z, audit["subjects"][rows],
                                              repeats=repeats, support_noise=3.)
                assert np.array_equal(people, found)
                all_scores.setdefault(arm, []).append(scores)
                noisy_scores.setdefault(arm, []).append(stress)
                paths.setdefault(arm, []).append(str(source_run.resolve()))
                np.savez(path / "scores.npz", scores=scores, noise_stress=stress, enrollment_mean=baseline, people=people)
        tune_mask, check_mask = np.isin(people, tune), np.isin(people, check)
        means = {arm: np.mean(values, axis=0) for arm, values in all_scores.items()}
        # Select against the strongest tuned simple-offset baseline, not only lambda=3.
        base_index = int(np.argmin(means["population"][:4, tune_mask].mean(axis=(1, 2))))
        candidate = min(((float(value[i, tune_mask].mean()), arm, i) for arm, value in means.items()
                         for i in range(len(SETTINGS))), key=lambda v: v[0])
        _, arm, index = candidate
        frozen = {"arm": arm, "setting_index": index, "setting": SETTINGS[index],
                  "baseline_setting_index": base_index, "baseline_setting": SETTINGS[base_index]}
        atomic_json(output / "selection.json", frozen)
        a = means["population"][base_index, check_mask]
        b = means[arm][index, check_mask]
        difference = b-a
        draws = np.random.default_rng(20261106).integers(len(a), size=(2000, len(a)))
        ci = np.quantile(difference[draws].mean(axis=(1, 2)), [.025, .975]).tolist()
        gain = float(1-b.mean()/a.mean())
        promote = gain >= .05 and ci[1] < 0 and bool(np.all(b.mean(0) <= a.mean(0)*1.05))
        chosen_arm, chosen_index = (arm, index) if promote else ("population", base_index)
        report = {"selection": frozen, "promoted": promote, "relative_combined_improvement": gain,
                  "check_baseline_mae": a.mean(0).tolist(), "check_candidate_mae": b.mean(0).tolist(),
                  "check_paired_difference_ci95": ci, "check_people": int(check_mask.sum()),
                  "selected_arm": chosen_arm, "selected_setting": SETTINGS[chosen_index],
                  "selected_runs": paths[chosen_arm], "scope": "development_random_windows_only",
                  "conditions": [{"arm": ar, "setting": SETTINGS[i],
                                  "tune_mae": v[i, tune_mask].mean(0).tolist(),
                                  "check_mae": v[i, check_mask].mean(0).tolist(),
                                  "check_noise_stress_mae": np.mean(noisy_scores[ar], axis=0)[i, check_mask].mean(0).tolist()}
                                 for ar, v in means.items() for i in range(len(SETTINGS))]}
        atomic_json(output / "report.json", report)
        np.savez(output / "scores.npz", **{a: np.array(s) for a, s in all_scores.items()}, people=people)
        atomic_json(output / "status.json", {"state": "completed", "selected_arm": chosen_arm})
        return report
    except BaseException as error:
        atomic_json(output / "status.json", {"state": "failed", "error": str(error)})
        raise
