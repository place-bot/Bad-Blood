"""Fit a personal BP bundle from data2 CSVs with one reference per recording."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from bp_runtime.preprocessing import from_raw_125
from bp_runtime.release import BundlePredictor, sha256
from .collected_finetune import event_features, export, fit
from .io import atomic_json

# Weak shrinkage toward the general head to favor fitting personal recordings.
PENALTY = 0.0001


def load(paths, exclusions=None):
    groups = defaultdict(list)
    raw_groups = defaultdict(list)
    seen_segments = set()
    seen_waves = set()
    for path in paths:
        with path.open(newline="") as stream:
            for row in csv.DictReader(stream):
                key = (path.stem, "", row["recording"])
                segment = (*key, row["segment"])
                if row["subject"] != path.stem or segment in seen_segments:
                    raise ValueError(f"Unexpected subject or duplicate segment in {segment}")
                seen_segments.add(segment)
                label = np.array(row["blood_pressure"].split("/"), dtype=float)
                if label.shape != (2,) or not np.isfinite(label).all() or not label[0] > label[1] > 0:
                    if exclusions is not None:
                        exclusions.append(dict(file=path.stem, recording=key[2], segment=row["segment"],
                                               reason="invalid reference", value=row["blood_pressure"]))
                        continue
                    raise ValueError(f"Invalid reference in {segment}")
                raw = np.array([[float(row[f"{channel}_{i}"]) for i in range(1250)]
                                for channel in ("ecg", "ppg")])
                flat = np.any(np.ptp(raw, axis=1) == 0)
                if flat and exclusions is not None:
                    exclusions.append(dict(file=path.stem, recording=key[2], segment=row["segment"],
                                           reason="flat waveform"))
                    continue
                if raw.tobytes() in seen_waves or flat:
                    raise ValueError(f"Duplicate or flat waveform in {segment}")
                seen_waves.add(raw.tobytes())
                groups[key].append((row["segment"], from_raw_125(raw), label))
                raw_groups[key].append(raw)
    return groups, raw_groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("files", nargs="+", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    ids = {p.stem for p in args.files}
    if len(ids) < 2 or len(ids) != len(args.files):
        raise ValueError("Provide at least two distinct file IDs")
    base = BundlePredictor(args.base)
    groups, raw = load(args.files)
    x, y, files, _ = event_features(base, groups)
    if set(files) != ids:
        raise ValueError("Each file must contain recordings")
    keys = sorted(groups)
    predictions = {
        "general": np.stack([base.predict(raw[k], "raw125").mean(0) for k in keys]),
        "held_out_personal": np.empty_like(y),
        "training_cuff_mean": np.empty_like(y),
    }
    for file_id in sorted(ids):
        test = files == file_id
        w, b = fit(base, x[~test], y[~test], PENALTY)
        predictions["held_out_personal"][test] = (x[test] @ w + b) * base.scale + base.center
        predictions["training_cuff_mean"][test] = y[~test].mean(0)

    training = dict(base_id=base.bundle_id, base_manifest_sha256=sha256(base.root / "manifest.json"),
                    inputs={p.stem: sha256(p) for p in args.files},
                    identity_assumption="Selected file IDs treated as one person; unverified",
                    input="assumed raw125", method="final linear layer ridge update",
                    penalty=PENALTY, grouping="mean hidden features per (file ID, recording)",
                    cuff_groups=len(keys), windows=sum(map(len, groups.values())))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        dest = Path(tmp) / "bundle"
        export(base, dest, x, y, training, PENALTY)
        model = BundlePredictor(dest)
        predictions["final_training_fit"] = np.stack([model.predict(raw[k], "raw125").mean(0)
                                                      for k in keys])
        report = dict(bundle_id=model.bundle_id, targets=["SBP", "DBP"], units="mmHg",
                      evaluation="Leave one entire file out; average window predictions per recording",
                      mae={n: np.abs(v-y).mean(0).tolist() for n, v in predictions.items()},
                      recordings=[dict(file=k[0], recording=k[2], windows=len(raw[k]),
                                       reference=y[i].tolist(),
                                       **{n: v[i].tolist() for n, v in predictions.items()})
                                  for i, k in enumerate(keys)])
        atomic_json(dest / "report.json", report)
        dest.rename(args.output)


if __name__ == "__main__":
    main()
