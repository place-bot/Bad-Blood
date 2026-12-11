"""Fit two independent compact CNN output layers from the collected raw125 CSVs."""

import argparse
import csv
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
import torch

from bp_runtime.preprocessing import from_raw_125
from bp_runtime.release import BundlePredictor, sha256
from .io import atomic_json, object_hash


def read_events(folder):
    groups = defaultdict(list)
    counts = {}
    # S001 numbers windows in "recording" and cuff groups in "segment_id".
    for path in sorted(folder.glob("*.csv")):
        audit = dict(rows=0, usable=0, excluded=0, retained_leadoff_samples=0)
        counts[path.stem] = audit
        with path.open(newline="") as stream:
            for row in csv.DictReader(stream):
                audit["rows"] += 1
                raw = np.array([[float(row[f"{ch}_{i}"]) for i in range(1250)]
                                for ch in ("ECG", "PPG")])
                lead = int(row["leadoff_samples"])
                label = np.array([float(row["SBP"]), float(row["DBP"])])
                if not 0 <= lead <= 1250:
                    raise ValueError("Invalid lead-off count")
                if (lead == 1250 or not np.isfinite(raw).all() or np.any(np.ptp(raw, axis=1) == 0)
                        or not np.isfinite(label).all() or not label[0] > label[1] > 0):
                    audit["excluded"] += 1
                    continue
                key = ("cuff_reading_id" if "cuff_reading_id" in row else
                       "segment_id" if path.stem == "S001" else "recording")
                stamp = row["timestamp_wall"]
                groups[path.stem, stamp[:10], row[key]].append((stamp, from_raw_125(raw), label))
                audit["usable"] += 1
                audit["retained_leadoff_samples"] += lead
    return groups, counts


def event_features(base, groups):
    features, labels, people, starts = [], [], [], []
    for (person, _, _), rows in sorted(groups.items()):
        stamps, waves, targets = zip(*rows)
        if not np.all(np.asarray(targets) == targets[0]):
            raise ValueError("Conflicting cuff labels within a group")
        with torch.inference_mode():
            hidden = base.model.head[:-1](base.model.body(torch.from_numpy(np.stack(waves))))
        features.append(hidden.double().mean(0).numpy())
        labels.append(targets[0])
        people.append(person)
        starts.append(min(stamps))
    return np.stack(features), np.stack(labels), np.array(people), np.array(starts)


def fit(base, x, y, penalty=1.0):
    # Closed-form ridge update to the final linear layer. Each cuff group counts once.
    layer = base.model.head[-1]
    with torch.no_grad():
        weight = layer.weight.double().numpy().T
        bias = layer.bias.double().numpy()
    residual = (y - base.center) / base.scale - (x @ weight + bias)
    centered = x - x.mean(0)
    delta = np.linalg.solve(centered.T @ centered + penalty * np.eye(x.shape[1]),
                            centered.T @ (residual - residual.mean(0)))
    return weight + delta, bias + residual.mean(0) - x.mean(0) @ delta


def evaluate(base, data, personal):
    x, y, people, starts = data
    errors = defaultdict(list)
    for person in sorted(set(people)):
        if personal and person != personal:
            continue
        test = people == person
        train = ~test
        if personal:
            last = max(starts[test])
            train = test & (starts < last)
            test = test & (starts == last)
        w, b = fit(base, x[train], y[train])
        with torch.no_grad():
            original = base.model.head[-1](torch.tensor(x[test], dtype=torch.float32)).numpy()
        predictions = {"fine_tuned": (x[test] @ w + b) * base.scale + base.center,
                       "original": original * base.scale + base.center,
                       "training_cuff_mean": y[train].mean(0)}
        for name, pred in predictions.items():
            errors[name].extend(abs(pred - y[test]))
    return {key: np.mean(vals, axis=0).tolist() for key, vals in errors.items()}


def export(base, dest, x, y, training, penalty=1.0, *, head=None):
    dest.mkdir()
    model = deepcopy(base.model)
    weight, bias = fit(base, x, y, penalty) if head is None else head
    with torch.no_grad():
        model.head[-1].weight.copy_(torch.from_numpy(weight.T))
        model.head[-1].bias.copy_(torch.from_numpy(bias))
    torch.save(model.state_dict(), dest / "weights.pt")
    with np.load(base.root / "golden.npz") as fixture:
        waves = fixture["waves"]
    with torch.inference_mode():
        predictions = model(torch.from_numpy(waves)).numpy() * base.scale + base.center
    np.savez(dest / "golden.npz", waves=waves, predictions=predictions)
    manifest = dict(base.manifest)
    del manifest["bundle_id"]
    manifest.update(training=training, sha256={n: sha256(dest / n) for n in ("weights.pt", "golden.npz")})
    manifest["bundle_id"] = "v2-" + object_hash(manifest)[:16]
    atomic_json(dest / "manifest.json", manifest)
    shutil.copyfile(base.root / "DATA_LICENSE.txt", dest / "DATA_LICENSE.txt")
    BundlePredictor(dest)  # Checks weights, runtime contract and golden predictions.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "data", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    base = BundlePredictor(args.base)
    groups, counts = read_events(args.data)
    data = event_features(base, groups)
    x, y, people, _ = data
    personal = min(set(people), key=lambda p: (-counts[p]["usable"],
                                               counts[p]["retained_leadoff_samples"], p))
    report = {"counts_by_file": counts, "personal": personal, "mae_mmHg_order": ["SBP", "DBP"],
              "general_leave_one_person_out": evaluate(base, data, None),
              "personal_last_cuff_group": evaluate(base, data, personal)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temp:
        result = Path(temp) / "result"
        result.mkdir()
        for name, selected in [("general", np.ones(len(x), dtype=bool)), (personal, people == personal)]:
            selected_people = sorted(set(people[selected]))
            training = {"base_id": base.bundle_id, "base_manifest_sha256": sha256(args.base / "manifest.json"),
                        "method": "final linear layer ridge update, penalty 1, unpenalized intercept",
                        "input": "raw125", "grouping": "mean hidden features per cuff group",
                        "trainer_sha256": sha256(__file__), "cuff_groups": int(selected.sum()),
                        "windows": sum(counts[p]["usable"] for p in selected_people),
                        "inputs": {p: sha256(args.data / (p + ".csv")) for p in selected_people}}
            export(base, result / name, x[selected], y[selected], training)
        atomic_json(result / "report.json", report)
        result.rename(args.output)


if __name__ == "__main__":
    main()
