"""Shared grouping, locked-model inference and cuff-level scoring."""

import argparse
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
RUNTIME = ROOT / "population-evaluation"
TARGETS = ("SBP", "DBP")


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_data(path, policy):
    with np.load(path, allow_pickle=False) as f:
        schema = f["schema"].item()
        if (
            schema not in ("nd_cuff_windows_v1", "nd_cuff_windows_v2")
            or f["fs_hz"].item() != 125
            or list(f["channels"]) != ["ECG", "PPG"]
        ):
            raise ValueError("Incompatible dataset contract")
        d = {k: f[k] for k in ("subject", "event_id", "start_us", "bp", "leadoff", "ir_median")}
        if schema == "nd_cuff_windows_v1":
            d["waves_raw"], d["legacy_conflict"] = f["waves_raw"], f["legacy_conflict"]
            checked = bool(f["legacy_checked"].item())
            compact = np.zeros(len(d["bp"]), dtype=bool)
        else:
            d["waves_raw"] = f["waves"]
            d["legacy_conflict"] = np.zeros(len(d["bp"]), dtype=bool)
            checked = False
            compact = f["layout"] == "compact_export"
            status = f["qc_status"]
            if not np.array_equal(status, np.where(compact, "contact_qc_unavailable", "screened")):
                raise ValueError("Inconsistent source and contact-QC status")
            d["filename"], d["block_in_file"] = f["filename"], f["block_in_file"]
    n = len(d["bp"])
    if (
        d["waves_raw"].shape != (n, 2, 1250)
        or d["bp"].shape != (n, 2)
        or not n
        or any(len(v) != n for v in d.values())
    ):
        raise ValueError("Invalid array dimensions")
    if not np.isfinite(d["waves_raw"]).all() or not np.isfinite(d["bp"]).all():
        raise ValueError("Non-finite waveform or cuff value")
    if not np.all(np.diff(d["bp"], axis=1) < 0):
        raise ValueError("Expected systolic > diastolic pressure")
    if policy not in ("screened", "paired", "cuff", "exported"):
        raise ValueError(f"Unknown quality policy: {policy}")
    # The raw-sensor policies require the acquisition representation even in cuff-only scoring.
    mask = ~d["legacy_conflict"] & (compact if policy == "exported" else ~compact)
    if policy in ("paired", "screened"):
        mask &= (d["leadoff"] >= 0) & (d["leadoff"] < 1250)
    if policy == "screened":
        mask &= d["ir_median"] >= 1000
    codes = sorted(set(d["subject"]))
    groups = []
    compact_file = {}
    # A block always has one code and one label. Retain record chronology even if a window is screened out.
    for eid in np.unique(d["event_id"]):
        all_ix = np.flatnonzero(d["event_id"] == eid)
        s = d["subject"][all_ix[0]]
        if not np.all(d["subject"][all_ix] == s) or not np.all(
            d["bp"][all_ix] == d["bp"][all_ix[0]]
        ):
            raise ValueError("Mixed subject or cuff pair within one event")
        use = all_ix[mask[all_ix]]
        if len(use):
            if policy == "exported":
                # One file supplies the order for one code. Block numbers alone cannot order visits.
                files = set(d["filename"][all_ix])
                blocks = np.unique(d["block_in_file"][all_ix])
                name = d["filename"][use[0]]
                if len(files) != 1 or len(blocks) != 1 or compact_file.setdefault(s, name) != name:
                    raise ValueError("Compact recordings for one code need an unambiguous within-file order")
                begin = int(blocks[0])
                end = begin + 1
            else:
                begin = int(d["start_us"][all_ix].min())
                end = int(d["start_us"][all_ix].max()) + 10_000_000
            groups.append(
                dict(
                    s=str(s),
                    eid=int(eid),
                    ix=use,
                    ref=d["bp"][all_ix[0]],
                    begin=begin,
                    end=end,
                    source_order="file_recording_number" if policy == "exported" else "device_clock",
                )
            )
    groups.sort(key=lambda e: (e["s"], e["begin"]))
    for a, b in zip(groups, groups[1:]):
        if a["s"] == b["s"] and a["end"] > b["begin"]:
            raise ValueError("Within-subject cuff blocks overlap")
    counts = dict(
        total_windows=n,
        retained_windows=int(mask.sum()),
        total_blocks=len(set(d["event_id"])),
        retained_blocks=len(groups),
        total_codes=len(codes),
        retained_codes=len({e["s"] for e in groups}),
        historical_source_checked=checked,
        quality_policy=policy,
        compact_export_windows=int(compact.sum()),
        source_order="file_recording_number" if policy == "exported" else "device_clock",
    )
    return d, groups, codes, counts


class LockedModel:
    def __init__(self, path, adapter):
        self.adapter = None
        if adapter:
            spec = importlib.util.spec_from_file_location("field_user_adapter", adapter)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            self.adapter = module.load(path)
            if not callable(getattr(self.adapter, "predict_features", None)):
                raise ValueError("Adapter must implement predict_features(waves_raw)")
            self.identity = {
                "type": "custom",
                "adapter_sha256": sha(adapter),
                "model_id": str(self.adapter.model_id),
            }
            return
        import torch

        sys.path.insert(0, str(RUNTIME))
        from bp_runtime.models import make_model
        from bp_runtime.preprocessing import from_raw_125
        from bp_runtime.release import BundlePredictor

        self.transform = from_raw_125
        if path.is_dir() and (path / "manifest.json").is_file():
            predictor = BundlePredictor(path, threads=1)
            self.model, self.center, self.scale = (
                predictor.model,
                predictor.center,
                predictor.scale,
            )
            self.identity = {
                "type": "bp_release_v2",
                "model_id": predictor.bundle_id,
                "weights_sha256": sha(path / "weights.pt"),
            }
        else:
            file = path / "best.pt" if path.is_dir() else path
            cp = torch.load(file, map_location="cpu", weights_only=True)
            if cp.get("schema") != "bp_checkpoint_v1" or "selected_epoch" not in cp:
                raise ValueError(
                    "Expected a selected CRC best.pt, release bundle or --adapter"
                )
            if path.is_dir():
                status = json.loads((path / "status.json").read_text())
                if (
                    status["state"] != "completed"
                    or status["fingerprint"] != cp["fingerprint"]
                ):
                    raise ValueError(
                        "Training directory does not match a completed checkpoint"
                    )
            cfg = cp["config"]
            self.model = make_model(cfg["architecture"], cfg["attention"]).eval()
            self.model.load_state_dict(cp["model"], strict=True)
            self.center = np.asarray(cp["center"], np.float32)
            self.scale = np.asarray(cp["scale"], np.float32)
            self.identity = {
                "type": "bp_checkpoint_v1",
                "model_id": str(cp["fingerprint"]),
                "epoch": int(cp["selected_epoch"]),
                "weights_sha256": sha(file),
            }
        if (
            self.center.shape != (2,)
            or self.scale.shape != (2,)
            or not np.isfinite([self.center, self.scale]).all()
            or np.any(self.scale <= 0)
        ):
            raise ValueError("Invalid checkpoint target transform")
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.last = [
            m for m in self.model.head.modules() if isinstance(m, torch.nn.Linear)
        ][-1]

    def predict_features(self, w):
        if self.adapter is not None:
            p, z = self.adapter.predict_features(w)
        else:
            import torch

            buf = []
            handle = self.last.register_forward_pre_hook(
                lambda layer, args: buf.append(args[0].detach().cpu().numpy())
            )
            try:
                with torch.inference_mode():
                    x = np.stack([self.transform(a) for a in w])
                    out = self.model(torch.from_numpy(x)).detach().cpu().numpy()
                    p = out * self.scale + self.center
            finally:
                handle.remove()
            z = buf[0]
        p, z = np.asarray(p, float), np.asarray(z, float)
        if (
            p.shape != (len(w), 2)
            or z.ndim != 2
            or z.shape[0] != len(w)
            or z.shape[1] < 1
            or not np.isfinite(p).all()
            or not np.isfinite(z).all()
        ):
            raise ValueError("Invalid mmHg predictions or feature matrix")
        return p, z


def observations(d, groups, model, batch):
    if batch < 1:
        raise ValueError("Batch size must be positive")
    if any(e["source_order"] == "file_recording_number" for e in groups) and model.adapter is None:
        raise ValueError("Compact export amplitudes have unconfirmed preprocessing. Supply a compatible --adapter for --quality exported.")
    ix = np.concatenate([e["ix"] for e in groups])
    outputs = [
        model.predict_features(d["waves_raw"][ix[i : i + batch]])
        for i in range(0, len(ix), batch)
    ]
    p = np.concatenate([a for a, b in outputs])
    z = np.concatenate([b for a, b in outputs])
    at = 0
    for e in groups:
        sl = slice(at, at + len(e["ix"]))
        at = sl.stop
        e["p"] = p[sl].mean(0)
        e["z"] = z[sl].mean(0)
        e["wp"] = p[sl]
    return groups


def scores(y, p, subjects):
    y, p, subjects = np.asarray(y), np.asarray(p), np.asarray(subjects)
    if not len(y):
        return None
    err = p - y
    ae = np.abs(err)
    names = sorted(set(subjects))
    out = {}
    for j, target in enumerate(TARGETS):
        e = err[:, j]
        a = ae[:, j]
        per = [float(np.mean(a[subjects == s])) for s in names]
        out[target] = dict(
            n=len(e),
            n_subjects=len(names),
            mae=float(a.mean()),
            rmse=float(np.sqrt((e**2).mean())),
            signed_bias=float(e.mean()),
            sample_error_sd=float(e.std(ddof=1)) if len(e) > 1 else None,
            within={
                str(k): {
                    "count": int((a <= k).sum()),
                    "fraction": float((a <= k).mean()),
                }
                for k in (5, 10, 15)
            },
            macro_person_mae=float(np.mean(per)),
            person_mae_median=float(np.median(per)),
            person_mae_q25=float(np.percentile(per, 25)),
            person_mae_q75=float(np.percentile(per, 75)),
            person_mae_min=min(per),
            person_mae_max=max(per),
        )
    return out


def packed_rows(events, method, pred):
    return [
        dict(
            subject=e["s"],
            event_id=e["eid"],
            windows=len(e["ix"]),
            method=method,
            cuff_SBP=float(e["ref"][0]),
            cuff_DBP=float(e["ref"][1]),
            predicted_SBP=float(v[0]),
            predicted_DBP=float(v[1]),
        )
        for e, v in zip(events, pred, strict=True)
    ]


def write_scores(directory, rows):
    fields = (
        "subject",
        "event_id",
        "windows",
        "method",
        "cuff_SBP",
        "cuff_DBP",
        "predicted_SBP",
        "predicted_DBP",
    )
    with (directory / "event_predictions.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows(rows)

    def score(group):
        return scores(
            [[r["cuff_SBP"], r["cuff_DBP"]] for r in group],
            [[r["predicted_SBP"], r["predicted_DBP"]] for r in group],
            [r["subject"] for r in group],
        )

    summary = {}
    subject_rows = []
    for m in sorted({r["method"] for r in rows}):
        selected = [r for r in rows if r["method"] == m]
        summary[m] = score(selected)
        for s in sorted({r["subject"] for r in selected}):
            results = score([r for r in selected if r["subject"] == s])
            for k, v in results.items():
                subject_rows.append(
                    dict(
                        subject=s,
                        method=m,
                        target=k,
                        blocks=v["n"],
                        mae=v["mae"],
                        rmse=v["rmse"],
                        signed_bias=v["signed_bias"],
                        sample_error_sd=v["sample_error_sd"],
                        **{
                            f"within_{n}_fraction": v["within"][str(n)]["fraction"]
                            for n in (5, 10, 15)
                        },
                    )
                )
    with (directory / "per_subject.csv").open("w", newline="") as f:
        w = csv.DictWriter(
            f,
            [
                "subject",
                "method",
                "target",
                "blocks",
                "mae",
                "rmse",
                "signed_bias",
                "sample_error_sd",
                "within_5_fraction",
                "within_10_fraction",
                "within_15_fraction",
            ],
        )
        w.writeheader()
        w.writerows(subject_rows)
    return summary


def write_json(path, o):
    path.write_text(json.dumps(o, indent=2, allow_nan=False) + "\n")


def parser(desc):
    a = argparse.ArgumentParser(description=desc)
    a.add_argument("--data", required=True, type=Path)
    a.add_argument("--model", type=Path)
    a.add_argument(
        "--adapter",
        type=Path,
        help="Optional local adapter for a different checkpoint family",
    )
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--batch", type=int, default=64)
    a.add_argument(
        "--quality", choices=("screened", "paired", "cuff", "exported"), default="screened"
    )
    return a


def run_to_new_directory(args, action):
    os.umask(0o077)
    if args.out.exists():
        raise FileExistsError("Choose a new output directory for this run")
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=args.out.parent) as tmp:
        dest = Path(tmp) / "results"
        dest.mkdir()
        action(args, dest)
        if args.out.exists():
            raise FileExistsError(args.out)
        dest.rename(args.out)
