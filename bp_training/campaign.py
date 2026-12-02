"""Audit selected-epoch histories without confusing them with fresh evaluations."""

import json
import math
from pathlib import Path
import statistics

from .io import atomic_json, object_hash


def summarize_histories(runs, output, seeds=(20260923, 20260924, 20260925)):
    # Standard-library only: this reads small JSON files, not waves or GPU state.
    output = Path(output).resolve()
    from .io import ROOT
    if output == ROOT or ROOT in output.parents:
        raise ValueError("Detailed campaign artifacts must be outside the public repository")
    if output.exists():
        raise FileExistsError(output)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Expected seeds must be distinct and nonempty")
    groups, identity = {}, None
    for directory in runs:
        directory = Path(directory)
        status = json.loads((directory / "status.json").read_text())
        if status["state"] != "completed":
            raise ValueError("Only completed runs can enter a campaign summary")
        config = json.loads((directory / "config.json").read_text())
        provenance = json.loads((directory / "provenance.json").read_text())
        if provenance["config"] != config:
            raise ValueError("Run configuration differs from recorded provenance")
        if object_hash(json.loads((directory / "dataset.json").read_text())) != provenance["dataset_hash"]:
            raise ValueError("Run dataset differs from recorded provenance")
        compatibility = {k: provenance[k] for k in ("config", "dataset_hash", "source_hash", "environment")}
        if object_hash(compatibility) != status["fingerprint"]:
            raise ValueError("Run status fingerprint differs from provenance")
        if object_hash(provenance["code"]["files"]) != provenance["source_hash"]:
            raise ValueError("Recorded source file hashes differ from provenance")
        current = (provenance["dataset_hash"], object_hash(provenance["code"]["files"]))
        if identity is not None and identity != current:
            raise ValueError("Campaign runs must share the same dataset and source files")
        identity = current
        history = json.loads((directory / "history.json").read_text())
        if (not history or history[-1]["epoch"] != status["epoch"] or
                [e["epoch"] for e in history] != list(range(1, status["epoch"] + 1))):
            raise ValueError("Incomplete or inconsistent completed history")
        for entry in history:
            values = entry["validation"]["macro_mae"]
            primary = entry["validation"]["primary"]
            if (len(values) != 2 or any(not math.isfinite(v) or v < 0 for v in values) or
                    not math.isfinite(primary) or not math.isclose(primary, statistics.mean(values), abs_tol=1e-9)):
                raise ValueError("Invalid history validation metric")
        best = min(history, key=lambda e: e["validation"]["primary"])
        if best["epoch"] != status["best_epoch"]:
            raise ValueError("Selected epoch disagrees with completed history")
        seed = config.pop("seed")
        group = groups.setdefault(object_hash(config), {"config_without_seed": config, "runs": {}})
        if seed in group["runs"]:
            raise ValueError("Duplicate seed in campaign condition")
        group["runs"][seed] = {"run": str(directory.resolve()), "selected_epoch": best["epoch"],
                               "macro_mae": best["validation"]["macro_mae"],
                               "primary": best["validation"]["primary"],
                               "mean_epoch_seconds": statistics.mean(e["seconds"] for e in history),
                               "selected_epoch_clipped_fraction": best["clipped_fraction"]}
    if not groups:
        raise ValueError("No runs supplied")
    for group in groups.values():
        if set(group["runs"]) != set(seeds):
            raise ValueError("Incomplete or unexpected seed set")
        values = [group["runs"][s] for s in seeds]
        group["mean_macro_mae"] = [statistics.mean(v["macro_mae"][i] for v in values) for i in (0, 1)]
        group["primary_mean"] = statistics.mean(v["primary"] for v in values)
        group["primary_seed_sd"] = statistics.stdev(v["primary"] for v in values) if len(values) > 1 else None
    result = {"schema": "bp_history_campaign_v1", "dataset_hash": identity[0], "source_files_hash": identity[1],
              "expected_seeds": list(seeds),
              "conditions": sorted(groups.values(), key=lambda g: g["primary_mean"]),
              "scope": "Saved selected-epoch development histories; not independent checkpoint re-evaluation, "
                       "ensemble performance, personalization performance or a promotion decision."}
    atomic_json(output, result)
    return result


def evaluate_campaign(runs, output, seeds=(20260923, 20260924, 20260925)):
    """Evaluate an explicit complete campaign into a fresh private directory.

    Keep the existing runs and reports intact. A failed batch retains its outputs
    and a failed status; it is never labeled complete or silently overwritten.
    """
    from .evaluate import evaluate_run, summarize_evaluations
    from .io import code_provenance
    from .trainer import external_output
    output = external_output(output)
    if output.exists():
        raise FileExistsError(output)
    runs = [Path(p).resolve() for p in runs]
    if len({p.name for p in runs}) != len(runs):
        raise ValueError("Campaign run directory names must be unique")
    output.mkdir(parents=True, mode=0o700, exist_ok=False)
    completed = []
    try:
        summarize_histories(runs, output / "history-summary.json", seeds)
        atomic_json(output / "evaluation-code.json", code_provenance())
        atomic_json(output / "status.json", {"state": "running", "runs": [str(p) for p in runs],
                                             "completed": completed})
        evaluations = []
        for run in runs:
            destination = output / run.name
            print(f"Evaluating {run.name}", flush=True)
            report = evaluate_run(run, destination)
            evaluations.append(destination)
            completed.append({"run": run.name, "macro_mae": report["metrics"]["macro_mae"]})
            atomic_json(output / "status.json", {"state": "running", "runs": [str(p) for p in runs],
                                                 "completed": completed})
        summary = summarize_evaluations(evaluations, output / "evaluation-summary.json", seeds)
        atomic_json(output / "status.json", {"state": "completed", "runs": [str(p) for p in runs],
                                             "completed": completed})
    except BaseException as error:
        atomic_json(output / "status.json", {"state": "failed", "completed": completed,
                                             "error": str(error)})
        raise
    return {"output": str(output), "state": "completed", "evaluated_runs": len(completed),
            "conditions": len(summary["conditions"])}
