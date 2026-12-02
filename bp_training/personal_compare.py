"""Exploratory personal-offset comparison when source chronology is unavailable.

Random disjoint windows are explicitly NOT later-session or cuff calibration
evidence. Query labels are used only for scoring; support/query rows are shared
across models, training seeds, enrollment sizes and regularization settings.
"""

import json
from pathlib import Path

import numpy as np

from .io import atomic_json, code_provenance, digest, object_hash
from .personalization import fit_offset


def episode_indices(indices, max_support, rng):
    indices = np.asarray(indices)
    if len(indices) <= max_support:
        raise ValueError("Every person needs more windows than the largest support budget")
    order = rng.permutation(indices)
    return order[:max_support], order[max_support:]


def _statistic(values, draws):
    """Values: seed x split x person x target; CIs resample people only."""
    people = values.mean(axis=(0, 1))
    sampled = people[draws].mean(axis=1)
    seed_means = values.mean(axis=(1, 2))
    return {"macro_mae": people.mean(0).tolist(), "primary": float(people.mean()),
            "per_training_seed_macro_mae": seed_means.tolist(),
            "training_seed_sd": seed_means.std(axis=0, ddof=1).tolist() if len(seed_means) > 1 else None,
            "support_split_primary_sd": float(values.mean(axis=(0, 2, 3)).std(ddof=1)) if values.shape[1] > 1 else None,
            "participant_ci95": np.quantile(sampled, [.025, .975], axis=0).tolist(),
            "primary_participant_ci95": np.quantile(sampled.mean(1), [.025, .975]).tolist()}


def run_random_protocol(labels, predictions, subjects, budgets=(1, 3, 6), shrinkages=(0., 3.),
                        repeats=20, split_seed=20261102, bootstrap=2000):
    """An intentionally named random-window protocol; no temporal claim is possible."""
    labels, subjects = np.asarray(labels), np.asarray(subjects)
    if (labels.ndim != 2 or labels.shape[1] != 2 or subjects.shape != (len(labels),) or
            not np.isfinite(labels).all() or np.any(labels[:, 0] <= labels[:, 1]) or np.any(labels[:, 1] <= 0)):
        raise ValueError("Invalid labels/subjects")
    if (not budgets or any(type(k) is not int or k < 1 for k in budgets) or
            len(set(budgets)) != len(budgets) or not shrinkages or len(set(shrinkages)) != len(shrinkages) or
            any(type(v) not in (int, float) or not np.isfinite(v) or v < 0 for v in shrinkages) or
            type(repeats) is not int or repeats < 1 or type(bootstrap) is not int or bootstrap < 1):
        raise ValueError("Invalid episode configuration")
    if set(predictions) != {"A", "E"}:
        raise ValueError("Expected explicit A and E predictions")
    shape = predictions["A"].shape
    if len(shape) != 3 or shape[1:] != labels.shape or shape[0] < 1:
        raise ValueError("Predictions must be seed x row x target")
    for p in predictions.values():
        if p.shape != shape or not np.isfinite(p).all():
            raise ValueError("Mismatched or nonfinite predictions")
    people = np.unique(subjects)
    nseed = shape[0]
    scores, descriptors = {}, {}

    def allocate(name, **description):
        scores[name] = np.empty((nseed, repeats, len(people), 2), dtype=np.float64)
        descriptors[name] = description

    for model in ("A", "E"):
        allocate(model + "/population", model=model, method="population", support_events=0, shrinkage_events=None)
    for k in budgets:
        for method in ("support_mean", "last_support_reference"):
            allocate(f"{method}/{k}", model=None, method=method, support_events=k, shrinkage_events=None)
        for model in ("A", "E"):
            for lam in shrinkages:
                allocate(f"{model}/offset/{k}/{float(lam)}", model=model, method="offset", support_events=k,
                         shrinkage_events=float(lam))
    rng = np.random.default_rng(split_seed)
    splits = []
    for person_index, person in enumerate(people):
        indices = np.flatnonzero(subjects == person)
        for repeat in range(repeats):
            support, query = episode_indices(indices, max(budgets), rng)
            splits.append({"person_index": person_index, "repeat": repeat,
                           "support_indices": support.tolist(), "query_indices": query.tolist()})
            yq = labels[query]
            for model, p in predictions.items():
                scores[model + "/population"][:, repeat, person_index] = np.abs(p[:, query] - yq).mean(1)
            for k in budgets:
                ys = labels[support[:k]]
                scores[f"support_mean/{k}"][:, repeat, person_index] = np.abs(yq - ys.mean(0)).mean(0)
                scores[f"last_support_reference/{k}"][:, repeat, person_index] = np.abs(yq - ys[-1]).mean(0)
                for model, p in predictions.items():
                    for lam in shrinkages:
                        offsets = np.stack([fit_offset(ys, seed_predictions[support[:k]], lam)
                                            for seed_predictions in p])
                        scores[f"{model}/offset/{k}/{float(lam)}"][:, repeat, person_index] = np.abs(
                            p[:, query] + offsets[:, None, :] - yq).mean(1)
    draws = np.random.default_rng(split_seed + 1).integers(len(people), size=(bootstrap, len(people)))
    conditions = [{"id": key, **descriptors[key], **_statistic(value, draws)} for key, value in scores.items()]
    comparisons = []
    for k in budgets:
        for lam in shrinkages:
            a, e = f"A/offset/{k}/{float(lam)}", f"E/offset/{k}/{float(lam)}"
            for candidate, baseline in ((e, a), (a, "A/population"), (e, "E/population"),
                                        (a, f"support_mean/{k}"), (e, f"support_mean/{k}")):
                difference = scores[candidate] - scores[baseline]
                people_difference = difference.mean(axis=(0, 1))
                samples = people_difference[draws].mean(1)
                comparisons.append({"candidate": candidate, "baseline": baseline,
                                    "candidate_minus_baseline_mae": people_difference.mean(0).tolist(),
                                    "primary_difference": float(people_difference.mean()),
                                    "paired_participant_ci95": np.quantile(samples, [.025, .975], axis=0).tolist(),
                                    "primary_paired_participant_ci95": np.quantile(samples.mean(1), [.025, .975]).tolist()})
    return {"participants": len(people), "windows": len(labels), "conditions": conditions,
            "comparisons": comparisons}, scores, splits, people


def load_predictions(evaluations, audit, seeds):
    """Verify alignment to the audited population validation cohort and recipes."""
    loaded, records, canonical, recipe = {}, [], None, None
    for model in ("A", "E"):
        by_seed = {}
        for directory in evaluations[model]:
            directory = Path(directory)
            report = json.loads((directory / "report.json").read_text())
            p = report["provenance"]
            c = dict(p["config"])
            seed, architecture = c.pop("seed"), c.pop("architecture")
            if (p["kind"] != "development" or p["dataset_hash"] != audit["hash"] or
                    architecture != {"A": "v1", "E": "wider_resnet"}[model] or c["attention"] != "none"):
                raise ValueError("Prediction provenance does not match the A/E development comparison")
            if recipe is not None and c != recipe:
                raise ValueError("A and E must differ only in architecture and training seed")
            recipe = c
            if seed in by_seed:
                raise ValueError("Duplicate training seed")
            with np.load(directory / "predictions.npz", allow_pickle=False) as f:
                rows, labels, subjects, pred = [np.array(f[k]) for k in ("rows", "labels", "subjects", "predictions")]
            expected_rows = audit["indices"]["validation"]
            if (not np.array_equal(rows, expected_rows) or not np.array_equal(labels, audit["labels"][rows]) or
                    not np.array_equal(subjects, audit["subjects"][rows]) or pred.shape != labels.shape or
                    not np.isfinite(pred).all()):
                raise ValueError("Predictions are not aligned to the audited validation rows")
            reference = (rows, labels, subjects)
            if canonical is not None and any(not np.array_equal(x, y) for x, y in zip(canonical, reference)):
                raise ValueError("Prediction files are not aligned")
            canonical = reference
            by_seed[seed] = pred
            records.append({"model": model, "seed": seed, "directory": str(directory.resolve()),
                            "report_sha256": digest(directory / "report.json"),
                            "predictions_sha256": digest(directory / "predictions.npz")})
        if set(by_seed) != set(seeds):
            raise ValueError("Incomplete or unexpected training seed set")
        loaded[model] = np.stack([by_seed[s] for s in seeds])
    return canonical, loaded, records


def compare_personal_offsets(a_evaluations, e_evaluations, training_manifest, output,
                             seeds=(20260923, 20260924, 20260925), repeats=20, bootstrap=2000):
    from .data import validate_manifest
    from .trainer import external_output
    output = external_output(output)
    if output.exists():
        raise FileExistsError(output)
    if len(set(seeds)) != len(seeds) or not seeds:
        raise ValueError("Distinct nonempty training seeds required")
    audit = validate_manifest(training_manifest)
    if audit["manifest"]["role"] != "development":
        raise ValueError("This exploratory comparison only accepts development data")
    canonical, predictions, inputs = load_predictions({"A": a_evaluations, "E": e_evaluations}, audit, seeds)
    protocol = {"schema": "bp_exploratory_personal_comparison_v1", "mode": "random_disjoint_windows",
                "dataset_hash": audit["hash"], "training_seeds": list(seeds), "support_budgets": [1, 3, 6],
                "shrinkage_events": [0., 3.], "primary_setting": {"support_events": 6, "shrinkage_events": 3.},
                "repeats": repeats, "split_seed": 20261102, "bootstrap": bootstrap,
                "query_rule": "All windows outside the shared six-window support pool, identical across conditions",
                "inputs": inputs, "code": code_provenance(),
                "limitations": ["Chronology/session identity unavailable: not later-session or return-visit evidence.",
                                "Arterial-window labels are not independent cuff enrollment measurements.",
                                "Population-validation people were used for checkpoint/architecture selection; this remains development.",
                                "Repeated partitions and model seeds are averaged, not treated as independent people.",
                                "Intervals resample participants conditional on these models and this exploratory protocol.",
                                "The last-support baseline uses random support order, not real chronological recency.",
                                "No comparison can establish accuracy on the user's sensors or select a validated personal release."]}
    output.mkdir(parents=True, mode=0o700, exist_ok=False)
    atomic_json(output / "protocol.json", protocol)
    atomic_json(output / "status.json", {"state": "running"})
    try:
        rows, labels, subjects = canonical
        report, scores, splits, people = run_random_protocol(labels, predictions, subjects,
                                                            repeats=repeats, bootstrap=bootstrap)
        report.update(protocol_sha256=object_hash(protocol), protocol=protocol)
        atomic_json(output / "report.json", report)
        # Private reproducibility artifacts retain explicit episode row indices.
        atomic_json(output / "episodes.json", {"people": people.tolist(), "prediction_rows": rows.tolist(),
                                               "episodes": splits})
        np.savez(output / "person_errors.npz", **scores)
        atomic_json(output / "status.json", {"state": "completed", "participants": report["participants"]})
    except BaseException as error:
        atomic_json(output / "status.json", {"state": "failed", "error": str(error)})
        raise
    return report
