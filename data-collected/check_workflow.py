"""End-to-end synthetic regression check. No participant records or trained research weights."""

import csv
from datetime import datetime, timedelta
import io
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import zipfile
import numpy as np
import torch

from workflow import ROOT, RUNTIME, LockedModel, load_data, observations, scores

sys.path.insert(0, str(RUNTIME))
from bp_runtime.models import make_model
from bp_runtime.preprocessing import from_raw_125, CONTRACT
from bp_runtime.release import runtime_hashes, sha256
from bp_runtime.models import ARCHITECTURE_VERSION


def call(script, *args):
    subprocess.run(
        [sys.executable, str(ROOT / script), *map(str, args)],
        check=True,
        capture_output=True,
        text=True,
    )


def synthetic_zip(path):
    cols = [
        "subject_id",
        "segment_id",
        "cuff_reading_id",
        "timestamp_wall",
        "SBP",
        "DBP",
        "leadoff_samples",
    ]
    cols += [f"{c}_{i}" for c in ("ECG", "PPG") for i in range(1250)]
    t = np.arange(1250) / 125
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for n in (8, 7, 5, 3, 2, 1):
            buf = io.StringIO()
            w = csv.writer(buf)
            w.writerow(cols)
            for i in range(n):
                for k in range(2):
                    stamp = datetime(2020, 1, 1) + timedelta(seconds=90 * i + 10 * k)
                    ecg = np.round(
                        600 + 50 * np.sin(2 * np.pi * (1 + i / 30) * t + k), 2
                    )
                    ppg = np.round(
                        5000 + 250 * np.sin(2 * np.pi * (1 + i / 30) * t - 0.4 + k), 2
                    )
                    w.writerow(
                        [
                            f"sim{n}",
                            2 * i + k + 1,
                            i + 1,
                            stamp.isoformat(),
                            105 + n + i,
                            60 + i,
                            0,
                            *ecg,
                            *ppg,
                        ]
                    )
            z.writestr(f"sim{n}.csv", buf.getvalue())


def check_compact_export(tmp, first):
    # Exercise signed optical samples, absent clocks and source-row exclusions.
    compact = tmp / "compact.zip"
    text = io.StringIO()
    writer = csv.writer(text)
    writer.writerow(["subject", "recording", "segment", "blood_pressure"]
                    + [f"{c}_{i}" for c in ("ecg", "ppg") for i in range(1250)])
    t = np.arange(1250) / 125
    wave = np.stack([np.sin(t), 23 * np.cos(t)])
    records = [(1, 1, 1), (1, 2, 1), (1, 3, 2), (1, 4, 3),
               (2, 1, 4), (2, 2, 5), (3, 1, 6), (3, 2, 7)]
    for rec, seg, scale in records:
        samples = wave * scale
        if (rec, seg) == (1, 3):
            samples[0] = 0
        writer.writerow(["sim-compact", rec, seg, "50/80" if rec == 2 else "115/70",
                         *samples[0], *samples[1]])
    with zipfile.ZipFile(compact, "w") as z:
        z.writestr("compact.csv", text.getvalue())
    dest = tmp / "merged"
    call("data/merge_batches.py", "--data1", first, "--data2", compact, "--out", dest)
    public = json.loads((dest / "aggregate.json").read_text())
    inv = public["data2"]
    assert inv["retained"] == {"windows": 4, "cuff_blocks": 2, "codes": 1}
    assert inv["exclusions"]["low_raw_ir"] is None
    assert [inv["exclusions"][k] for k in ("invalid_cuff", "constant_ecg", "duplicate_wave")] == [2, 1, 1]
    with np.load(dest / "data2" / "recordings.npz", allow_pickle=False) as d:
        assert d["csv_data_row"].tolist() == [1, 4, 7, 8]
        np.testing.assert_array_equal(d["waves"][0], wave)
        assert (d["leadoff"] == -1).all() and (d["start_us"] == -1).all() and np.isnan(d["ir_median"]).all()
    _, g, _, counts = load_data(dest / "recordings.npz", "screened")
    # The legacy synthetic fixture reuses each earlier waveform across different
    # codes and cuff labels. Only its last pair belongs to a single code.
    assert public["data1"]["exclusions"]["conflicting_duplicate"] == 50
    assert len(g) == 1 and counts["retained_windows"] == 2
    d, g, _, counts = load_data(dest / "recordings.npz", "exported")
    assert len(g) == 2 and counts["retained_windows"] == 4
    assert [e["begin"] for e in g] == [1, 3]
    class RawModel:
        adapter = None
    try:
        observations(d, g, RawModel(), 4)
    except ValueError as error:
        assert "compatible --adapter" in str(error)
    else:
        raise AssertionError("The raw-model preprocessing received compact waveform amplitudes")
    call("personal-calibration/run.py", "--data", dest / "data2" / "recordings.npz",
         "--quality", "exported", "--check-only", "--out", tmp / "compact-split")
    split = json.loads((tmp / "compact-split" / "eligibility.json").read_text())
    assert (split["planned_train_blocks"], split["planned_test_blocks"]) == (1, 1)


def check():
    torch.manual_seed(503)
    torch.set_num_threads(1)
    with TemporaryDirectory() as tmp:
        t = Path(tmp)
        synthetic_zip(t / "synthetic.zip")
        check_compact_export(t, t / "synthetic.zip")
        data = t / "study.npz"
        call("data/prepare.py", "--archive", t / "synthetic.zip", "--out", data)
        model = make_model("v1", "none").eval()
        cp = dict(
            schema="bp_checkpoint_v1",
            model=model.state_dict(),
            selected_epoch=1,
            config=dict(architecture="v1", attention="none"),
            fingerprint="synthetic-demo",
            center=[113.0, 72.0],
            scale=[12.0, 8.0],
        )
        best = t / "best.pt"
        torch.save(cp, best)
        call(
            "population-evaluation/run.py",
            "--data",
            data,
            "--model",
            best,
            "--out",
            t / "pop",
        )
        met = json.loads((t / "pop" / "metrics.json").read_text())
        assert met["event_metrics"]["population"]["SBP"]["n"] == 26
        assert met["window_metrics_secondary"]["SBP"]["n"] == 52

        call(
            "personal-calibration/run.py",
            "--data",
            data,
            "--model",
            best,
            "--out",
            t / "cal",
        )
        metrics = json.loads((t / "cal" / "metrics.json").read_text())
        expected = {
            "sim1": (0, 0),
            "sim2": (1, 1),
            "sim3": (2, 1),
            "sim5": (4, 1),
            "sim7": (5, 2),
            "sim8": (6, 2),
        }
        assert metrics["split_policy"] == "chronological_80_20_per_person"
        assert metrics["eligible_subjects"] == 5
        assert metrics["planned_train_blocks"] == 18
        assert metrics["planned_test_blocks"] == 7
        assert set(metrics["event_metrics"]) == {
            "personal_mean",
            "bias_correction",
            "population",
            "personal_ridge",
        }
        d, g, _, _ = load_data(data, "screened")
        split_by_code = {x["subject"]: x for x in metrics["subjects"]}
        assert split_by_code.keys() == expected.keys()
        for code, (train, test) in expected.items():
            entry = split_by_code[code]
            ids = [e["eid"] for e in g if e["s"] == code]
            assert (entry["train_blocks"], entry["test_blocks"]) == (train, test)
            assert entry["train_event_ids"] == ids[:train]
            assert entry["test_event_ids"] == ids[train : train + test]
            assert entry["eligible"] == (test > 0)
        for method in metrics["event_metrics"].values():
            assert all(
                target["n"] == 7 and target["n_subjects"] == 5
                for target in method.values()
            )
        # Explicit legacy budgets still reproduce the old fixed-count split.
        call(
            "personal-calibration/run.py",
            "--data", data, "--enroll", 6, "--check-only",
            "--out", t / "fixed",
        )
        fixed = json.loads((t / "fixed" / "eligibility.json").read_text())
        assert fixed["split_policy"] == "chronological_fixed_enrollment"
        assert (fixed["eligible_subjects"], fixed["planned_test_blocks"]) == (2, 3)
        subject = sorted(x["subject"] for x in metrics["subjects"] if x["eligible"])[0]
        events = [e for e in g if e["s"] == subject]
        n_train = expected[subject][0]
        observations(d, events, LockedModel(best, None), 8)
        adapters = sorted((t / "cal" / "personal_models").glob("*.npz"))
        with np.load(adapters[0], allow_pickle=False) as w:
            assert w["subject"].item() == subject
            assert np.array_equal(
                w["enrollment_event_ids"], [e["eid"] for e in events[:n_train]]
            )
            q = events[n_train]
            value = q["p"] + w["intercept"] + (q["z"] - w["feature_center"]) @ w["coef"]
        with (t / "cal" / "event_predictions.csv").open() as f:
            records = list(csv.DictReader(f))
        for code, entry in split_by_code.items():
            for method in metrics["event_metrics"]:
                scored = [
                    int(r["event_id"]) for r in records
                    if r["subject"] == code and r["method"] == method
                ]
                assert scored == entry["test_event_ids"]
        got = next(
            r
            for r in records
            if r["subject"] == subject
            and int(r["event_id"]) == q["eid"]
            and r["method"] == "personal_ridge"
        )
        np.testing.assert_allclose(
            value, [float(got["predicted_SBP"]), float(got["predicted_DBP"])], atol=1e-5
        )

        with np.load(data, allow_pickle=False) as pack:
            altered = {k: pack[k].copy() for k in pack.files}
        for entry in split_by_code.values():
            altered["bp"][np.isin(altered["event_id"], entry["test_event_ids"])] += 9
        changed = t / "altered.npz"
        np.savez_compressed(changed, **altered)
        call(
            "personal-calibration/run.py",
            "--data",
            changed,
            "--model",
            best,
            "--out",
            t / "cal2",
        )
        with (t / "cal2" / "event_predictions.csv").open() as f:
            changed_rows = list(csv.DictReader(f))
        assert len(records) == len(changed_rows)
        for a, b in zip(records, changed_rows):
            for k in ("cuff_SBP", "cuff_DBP"):
                assert float(b[k]) == float(a[k]) + 9
            for k in (
                "subject",
                "event_id",
                "method",
                "predicted_SBP",
                "predicted_DBP",
            ):
                assert a[k] == b[k]
        for path in adapters:
            with np.load(path, allow_pickle=False) as a, np.load(
                t / "cal2" / "personal_models" / path.name, allow_pickle=False
            ) as b:
                for key in a.files:
                    np.testing.assert_array_equal(a[key], b[key])
        # Official export contract and golden parity, using only generated fixtures.
        bundle = t / "bundle"
        bundle.mkdir()
        torch.save(model.state_dict(), bundle / "weights.pt")
        raw = d["waves_raw"][:3]
        x = np.stack([from_raw_125(w) for w in raw])
        with torch.inference_mode():
            gold = (
                model(torch.from_numpy(x)).numpy() * np.array(cp["scale"])
                + cp["center"]
            )
        np.savez(bundle / "golden.npz", waves=x, predictions=gold)
        manifest = dict(
            schema="bp_release_v2",
            contract=CONTRACT,
            architecture_version=ARCHITECTURE_VERSION,
            backend="pytorch_fp32",
            architecture="v1",
            attention="none",
            runtime_sha256=runtime_hashes(),
            sha256={k: sha256(bundle / k) for k in ("weights.pt", "golden.npz")},
            center=cp["center"],
            scale=cp["scale"],
            parameters=sum(p.numel() for p in model.parameters()),
            bundle_id="synthetic-export",
        )
        (bundle / "manifest.json").write_text(json.dumps(manifest))
        out, features = LockedModel(bundle, None).predict_features(raw)
        np.testing.assert_allclose(out, gold, atol=1e-4)
        assert features.shape == (3, 32)
        e = scores([[100, 70], [100, 70]], [[105, 65], [115, 80]], ["a", "b"])
        assert e["SBP"]["within"]["5"]["count"] == 1 and e["SBP"]["signed_bias"] == 10
        assert np.isclose(e["SBP"]["sample_error_sd"], np.sqrt(50))
        print(
            "Passed synthetic conversion, two checkpoint formats, cuff grouping, metrics, personal fitting, held-out label isolation and adapter replay."
        )


if __name__ == "__main__":
    check()
