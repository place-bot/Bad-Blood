"""Build and verify the compact A plus offset research release candidate."""

import json
import platform
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import numpy as np
import torch

from bp_runtime.release import BundlePredictor, sha256
from .evaluate import completed_checkpoint, evaluate_bundle
from .io import ROOT, atomic_json, code_provenance
from .release import export_run
from .trainer import external_output


def verify_evaluation_parity(reference, actual, tolerance=.01):
    """Compare all exported predictions, retaining row and reference identity."""
    with np.load(Path(reference) / "predictions.npz", allow_pickle=False) as a, \
            np.load(Path(actual) / "predictions.npz", allow_pickle=False) as b:
        for name in ("rows", "labels", "subjects"):
            if not np.array_equal(a[name], b[name]):
                raise ValueError(f"Export evaluation alignment mismatch: {name}")
        x, y = a["predictions"], b["predictions"]
        if x.shape != y.shape or not x.size or not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("Invalid export evaluation predictions")
        difference = float(np.max(np.abs(x - y)))
        if difference > tolerance:
            raise ValueError(f"Export prediction parity exceeded {tolerance} mmHg: {difference}")
        return {"records": len(x), "max_abs_difference_mmHg": difference,
                "tolerance_mmHg": tolerance}


def finalize_candidate(run_dir, reference_evaluation, output, selection_record=None):
    """No retraining or test-guided seed selection; keep the original A seed."""
    output = external_output(output)
    if output.exists():
        raise FileExistsError(output)
    run_dir, reference_evaluation = Path(run_dir), Path(reference_evaluation)
    selection = None
    setting = {"method": "offset", "shrinkage_events": 3., "ridge_lambda": None}
    if selection_record is not None:
        selection = json.loads(Path(selection_record).read_text())
        if (selection.get("scope") != "development_random_windows_only" or
                Path(selection["selected_runs"][0]).resolve() != run_dir.resolve()):
            raise ValueError("Optimization selection does not identify this deployment seed/run")
        setting = selection["selected_setting"]
        if setting["method"] not in ("offset", "ridge"):
            raise ValueError("Unknown selected adaptation method")
    cp = completed_checkpoint(run_dir)
    c = cp["config"]
    if (c["architecture"], c["attention"], c["loss"], c["balancing"], c["seed"]) != (
            "v1", "none", "standardized_mse", False, 20260923):
        raise ValueError("Final candidate requires the original A recipe and seed 20260923")
    reference = json.loads((reference_evaluation / "report.json").read_text())
    p = reference["provenance"]
    if (p["kind"] != "development" or p["dataset_hash"] != cp["dataset_hash"] or
            p["fingerprint"] != cp["fingerprint"] or p["config"] != c or
            p["selected_epoch"] != cp["selected_epoch"] or
            p["checkpoint_sha256"] != sha256(run_dir / "best.pt")):
        raise ValueError("Reference evaluation does not identify the selected checkpoint")
    output.mkdir(parents=True, mode=0o700)
    atomic_json(output / "status.json", {"state": "running"})
    try:
        device = output / "device"
        exported = export_run(run_dir, device / "model")
        report = evaluate_bundle(device / "model", run_dir / "dataset.json", output / "evaluation")
        parity = verify_evaluation_parity(reference_evaluation, output / "evaluation")
        # Copy only inference code and public replay fixtures into the portable package.
        runtime = device / "bp_runtime"
        runtime.mkdir()
        for name in ("__init__.py", "models.py", "preprocessing.py", "release.py", "personalization.py", "adaptation.py"):
            shutil.copy2(ROOT / "bp_runtime" / name, runtime / name)
        app = device / "deployment/raspberry-pi"
        app.mkdir(parents=True)
        for name in ("app.py", "acquisition.py", "bundle.py", "service.py", "sources.py",
                     "requirements-pi.txt", "ACQUISITION.md"):
            shutil.copy2(ROOT / "deployment/raspberry-pi" / name, app / name)
        shutil.copytree(ROOT / "deployment/raspberry-pi/web", app / "web")
        example = device / "data/PulseDB/examples"
        example.mkdir(parents=True)
        shutil.copy2(ROOT / "data/PulseDB/examples/real_20_segments.csv", example)
        shutil.copy2(ROOT / "data/PulseDB/LICENSE.txt", example.parent / "LICENSE.txt")
        shutil.copy2(ROOT / "bp_training/PERSONALIZATION.md", device / "ENROLLMENT.md")
        predictor = BundlePredictor(device / "model", threads=1)
        manifest = predictor.manifest
        protocol = {"schema": "bp_personal_protocol_v1", "scope": "prospective",
                    "participant_id": None, "sensor_config_id": None,
                    "base_manifest_sha256": sha256(device / "model/manifest.json"),
                    "support_events": 6, "shrinkage_events": setting["shrinkage_events"], "min_query_gap_seconds": 86400,
                    "require_new_session": True, "max_pairing_delay_seconds": 120,
                    "reference_kind": "cuff"}
        if setting["method"] == "ridge":
            protocol.update(schema="bp_personal_protocol_v2", method="ridge", ridge_lambda=setting["ridge_lambda"])
        # Null identities intentionally fail protocol validation until real setup is declared.
        atomic_json(device / "protocol.template.json", protocol)
        with np.load(device / "model/golden.npz", allow_pickle=False) as f:
            wave = f["waves"][:1]
        for _ in range(10):
            predictor.predict(wave)
        timings = []
        for _ in range(100):
            start = time.perf_counter()
            predictor.predict(wave)
            timings.append((time.perf_counter() - start) * 1000)
        benchmark = {"scope": "CRC CPU only; not Raspberry Pi performance", "machine": platform.machine(),
                     "torch": torch.__version__, "threads": 1, "batch_size": 1,
                     "input": "filtered, including per-window normalization", "iterations": 100,
                     "median_ms": float(np.median(timings)), "p95_ms": float(np.quantile(timings, .95))}
        card = {"schema": "bp_compact_candidate_v1", "bundle_id": exported["bundle_id"],
                "status": "research_candidate_not_prospectively_validated",
                "architecture": "v1", "parameters": manifest["parameters"],
                "weights_bytes": (device / "model/weights.pt").stat().st_size,
                "backend": "pytorch_fp32", "seed": c["seed"], "selected_epoch": cp["selected_epoch"],
                "selection": "First A seed retained; no best-seed selection or weight training on validation people",
                "adaptation_training": cp.get("adaptation_training"),
                "personalization": {**setting, "support_events": 6,
                                    "state": "awaiting_real_enrollment", "cuff_at_inference": False,
                                    "rationale": ("Selected by the recorded development optimization; not validated for cuff labels"
                                                  if selection else "Prespecified regularized primary protocol; not proven optimal for cuff labels")},
                "population_development_metrics": report["metrics"], "export_parity": parity,
                "host_benchmark": benchmark,
                "limits": ["Personalized scores from the A/E study are averages over seeds, not this artifact's prospective accuracy.",
                           "Random public windows do not establish later-session accuracy or cuff-level performance.",
                           "Target-device timing, physical acquisition, and later-session testing remain required."]}
        if selection:
            card["optimization"] = {k: selection[k] for k in ("promoted", "selected_arm", "selected_setting",
                                     "relative_combined_improvement", "check_baseline_mae", "check_candidate_mae",
                                     "check_paired_difference_ci95", "check_people", "scope")}
            card["optimization"]["selection_report_sha256"] = sha256(selection_record)
        atomic_json(device / "MODEL_CARD.json", card)
        (device / "README.md").write_text(
            "# Compact A + personal adaptation research candidate\n\n"
            "Run from this extracted directory in an environment with the dependencies in "
            "`deployment/raspberry-pi/requirements-pi.txt`.\n\n"
            "```bash\nsha256sum -c SHA256SUMS\n"
            "python deployment/raspberry-pi/app.py --bundle model --threads 1\n```\n\n"
            "This starts public recorded replay on localhost, not live sensor capture. "
            "Always pass `--bundle model`; the legacy default model is not included.\n\n"
            "For enrollment, copy `protocol.template.json` to private storage, fill the real person/setup IDs, "
            "and declare the acquisition procedure before collecting labels. Its proposed timing limits are "
            "a 120-second reference pairing limit and at least 24 hours after the last enrollment reference "
            "before a distinct query session. Verify that these match the collection protocol. "
            "Collect six distinct cuff-paired events (planned as three per visit on two visits), "
            "then use `enroll-personal` from the CRC checkout as described in `ENROLLMENT.md`. "
            "Use this package's `model` directory as the base bundle. The template's null IDs are "
            "deliberately invalid until configured. No individual correction has been fitted.\n\n"
            "Copy the resulting personal artifact here as `personal`, then run:\n\n"
            "```bash\npython deployment/raspberry-pi/app.py --bundle model --personalization personal "
            "--participant-id YOUR_ID --sensor-config-id YOUR_SETUP --threads 1 "
            "--raw-input /path/to/recorded.csv --session /path/to/session.json\n```\n\n"
            "This uses recorded raw replay. A hardware acquisition driver remains separate. "
            "Evaluate strictly later sessions with `evaluate-personal`; do not tune against those labels. "
            "The fitted model uses ECG/PPG only during inference. See `MODEL_CARD.json` for measured "
            "population errors and limits. CRC timing is not a Pi benchmark. "
            "Public replay data are CC BY-NC-SA 4.0; see `data/PulseDB/LICENSE.txt`.\n")
        # A fresh interpreter must load the copied runtime without this checkout on sys.path.
        check = """import sys, numpy as np
from pathlib import Path
root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root / 'deployment/raspberry-pi'))
from app import load_predictor
p, _, _, _ = load_predictor(root / 'model', threads=1)
with np.load(root / 'model/golden.npz', allow_pickle=False) as f:
    np.testing.assert_allclose(p.predict(f['waves']), f['predictions'], atol=.01, rtol=0)
import bp_runtime.release
assert Path(bp_runtime.release.__file__).resolve().is_relative_to(root)
"""
        subprocess.run([sys.executable, "-I", "-c", check, str(device)], cwd=device, check=True)
        files = sorted(p for p in device.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
        (device / "SHA256SUMS").write_text("".join(f"{sha256(p)}  {p.relative_to(device)}\n" for p in files))
        archive = output / "compact-a-personal-ready.tar.gz"
        with tarfile.open(archive, "w:gz") as tar:
            for p in files + [device / "SHA256SUMS"]:
                tar.add(p, arcname=str(Path("compact-a-personal-ready") / p.relative_to(device)), recursive=False)
        result = {"state": "completed", "bundle_id": exported["bundle_id"], "archive": str(archive),
                  "archive_sha256": sha256(archive), "export_parity": parity,
                  "portable_runtime_check": "passed", "code": code_provenance(),
                  "reference_report_sha256": sha256(reference_evaluation / "report.json"),
                  "reference_predictions_sha256": sha256(reference_evaluation / "predictions.npz")}
        atomic_json(output / "release.json", result)
        atomic_json(output / "status.json", {"state": "completed", "bundle_id": exported["bundle_id"]})
        return result
    except BaseException as error:
        atomic_json(output / "status.json", {"state": "failed", "error": str(error)})
        raise


def finalize_optimization(experiment, output):
    """Build the locked selected method without choosing a new model on check data."""
    from .evaluate import evaluate_run
    experiment, output = Path(experiment), external_output(output)
    if output.exists():
        raise FileExistsError(output)
    if json.loads((experiment / "status.json").read_text())["state"] != "completed":
        raise ValueError("Optimization must complete before release")
    selection = json.loads((experiment / "report.json").read_text())
    run = Path(selection["selected_runs"][0])
    output.mkdir(parents=True, mode=0o700)
    atomic_json(output / "status.json", {"state": "running"})
    try:
        evaluate_run(run, output / "checkpoint-evaluation", threads=1)
        result = finalize_candidate(run, output / "checkpoint-evaluation", output / "release",
                                    experiment / "report.json")
        atomic_json(output / "status.json", {"state": "completed", "bundle_id": result["bundle_id"]})
        return result
    except BaseException as error:
        atomic_json(output / "status.json", {"state": "failed", "error": str(error)})
        raise
