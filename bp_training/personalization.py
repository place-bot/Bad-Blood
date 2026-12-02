"""Fit only enrollment events; evaluate a frozen adapter on strictly later events."""

import json
from pathlib import Path

import numpy as np

from bp_runtime.personalization import PersonalPredictor, personal_runtime_hash
from bp_runtime.release import BundlePredictor, sha256
from .data import validate_manifest
from .io import atomic_json, object_hash
from .metrics import metrics
from .personal_data import read_events, read_protocol, usable_support, validate_query
from .trainer import external_output


def fit_offset(labels, predictions, shrinkage_events):
    """Minimize sum ||reference - base - offset||² + lambda ||offset||².

    Lambda is the number of zero-residual prior events. It must be frozen using
    development people, never selected by the new person's query error.
    """
    y, p = np.asarray(labels, dtype=np.float64), np.asarray(predictions, dtype=np.float64)
    if (y.shape != p.shape or y.ndim != 2 or y.shape[1] != 2 or not len(y) or
            not np.isfinite(y).all() or not np.isfinite(p).all() or
            type(shrinkage_events) not in (int, float) or
            not np.isfinite(shrinkage_events) or shrinkage_events < 0):
        raise ValueError("Invalid offset fitting inputs")
    return (y - p).sum(axis=0) / (len(y) + shrinkage_events)


def _predict(base, events, input_format):
    # No reference values, person IDs, session IDs or cuff values enter inference.
    indices = [i for i, e in enumerate(events) if e["waveform"] is not None]
    result = np.full((len(events), 2), np.nan, dtype=np.float64)
    for start in range(0, len(indices), 64):
        selected = indices[start:start + 64]
        waves = np.stack([np.load(events[i]["waveform_path"], allow_pickle=False) for i in selected])
        result[selected] = base.predict(waves, input_format=input_format)
    return result


def enroll_personal(bundle, training_manifest, protocol_path, support_path, output):
    """This entry point deliberately has no query data or test-label argument."""
    output = external_output(output)
    if output.exists():
        raise FileExistsError(output)
    protocol = read_protocol(protocol_path)
    base_hash = sha256(Path(bundle) / "manifest.json")
    if base_hash != protocol["base_manifest_sha256"]:
        raise ValueError("Protocol base bundle hash mismatch")
    base = BundlePredictor(bundle)
    training = validate_manifest(training_manifest)
    if (training["manifest"]["role"] != "development" or
            training["hash"] != base.manifest["training"]["dataset_hash"]):
        raise ValueError("Population training manifest does not match the base bundle")
    # Development episodes may use population-validation people. Prospective
    # claims exclude both population training and development-validation people.
    excluded = (training["subjects"] if protocol["scope"] == "prospective" else
                training["subjects"][training["indices"]["train"]])
    excluded = set(excluded)
    for key, entry in training["manifest"]["files"].items():
        if key.startswith("excluded_"):
            excluded.update(np.load(entry["path"], allow_pickle=False).astype(str).tolist())
    if protocol["participant_id"] in excluded:
        raise ValueError("Personal participant overlaps the prohibited population cohort")
    support = read_events(support_path, protocol)
    events = usable_support(support, protocol)
    predictions = _predict(base, events, support["value"]["input_format"])
    labels = np.asarray([e["reference_mmHg"] for e in events], dtype=np.float64)
    offset = fit_offset(labels, predictions, protocol["shrinkage_events"])
    adapter = {"schema": "bp_personal_offset_v1", "participant_id": protocol["participant_id"],
               "sensor_config_id": protocol["sensor_config_id"], "base_manifest_sha256": base_hash,
               "protocol_sha256": object_hash(protocol), "support_sha256": support["hash"],
               "input_format": support["value"]["input_format"],
               "support_events": len(events), "shrinkage_events": protocol["shrinkage_events"],
               "offset_mmHg": offset.tolist()}
    if protocol["schema"] == "bp_personal_protocol_v2":
        from bp_runtime.adaptation import predict_features, fit_residual_head, feature_runtime_hash
        waves = np.stack([np.load(e["waveform_path"], allow_pickle=False) for e in events])
        head_predictions, features = predict_features(base, waves, support["value"]["input_format"])
        if not np.allclose(predictions, head_predictions, atol=.01, rtol=0):
            raise ValueError("Residual-head feature extraction changed base predictions")
        head = fit_residual_head(features, labels, head_predictions, protocol["ridge_lambda"],
                                 protocol["shrinkage_events"])
        adapter.update(schema="bp_personal_ridge_v1", ridge_lambda=protocol["ridge_lambda"],
                       feature_runtime_sha256=feature_runtime_hash(), **head)
    output.mkdir(parents=True, mode=0o700, exist_ok=False)
    atomic_json(output / "adapter.json", adapter)
    atomic_json(output / "manifest.json", {
        "schema": "bp_personal_release_v1", "runtime_sha256": personal_runtime_hash(),
        "sha256": {"adapter.json": sha256(output / "adapter.json")},
        "status": "research_personal_candidate_requires_later_session_evaluation"})
    loaded = PersonalPredictor(bundle, output, protocol["participant_id"], protocol["sensor_config_id"])
    actual = _predict(loaded, events, support["value"]["input_format"])
    if protocol["schema"] == "bp_personal_protocol_v2":
        from bp_runtime.adaptation import apply_residual_head
        expected = apply_residual_head(features, head_predictions, head)
    else:
        expected = predictions + offset
    difference = float(np.max(np.abs(actual - expected)))
    if difference > .01:
        raise ValueError("Personal artifact prediction parity failed")
    # Only aggregate provenance is deployed. Enrollment waveforms/references stay
    # in their private source files, bound by the adapter's support hash.
    atomic_json(output / "export_check.json", {"max_abs_difference_mmHg": difference,
                                               "scope": "conversion_only_not_accuracy"})
    return {"output": str(output), "bundle_id": loaded.bundle_id,
            "support_events": len(events), "attempted_support_events": len(support["events"]),
            "max_abs_difference_mmHg": difference}


def _ordered(predictions):
    return (np.isfinite(predictions).all(1) & (predictions[:, 0] > predictions[:, 1]) &
            (predictions[:, 1] > 0))


def _scores(labels, predictions, mask, participant_id):
    if not mask.any():
        return None
    result = metrics(labels[mask], predictions[mask], np.repeat(participant_id, int(mask.sum())))
    # This field describes prefiltered offline arrays, not event availability.
    result.pop("coverage_of_eligible_rows")
    return result


def evaluate_personal(bundle, personal, protocol_path, support_path, query_path, output):
    """No fitting occurs here. Report all attempts and compare at matched coverage."""
    output = external_output(output)
    if output.exists():
        raise FileExistsError(output)
    protocol = read_protocol(protocol_path)
    predictor = PersonalPredictor(bundle, personal, protocol["participant_id"], protocol["sensor_config_id"])
    adapter = predictor.adapter
    if (object_hash(protocol) != adapter["protocol_sha256"] or
            protocol["base_manifest_sha256"] != adapter["base_manifest_sha256"]):
        raise ValueError("Protocol changed since enrollment")
    support = read_events(support_path, protocol)
    if support["hash"] != adapter["support_sha256"]:
        raise ValueError("Support changed since enrollment")
    support_events = usable_support(support, protocol)
    query = read_events(query_path, protocol)
    validate_query(support, query, protocol)
    events = query["events"]
    labels = np.asarray([e["reference_mmHg"] if e["reference_mmHg"] is not None else [np.nan, np.nan]
                         for e in events], dtype=np.float64)
    reference_available = np.isfinite(labels).all(1)
    base = _predict(predictor.base, events, query["value"]["input_format"])
    personal_predictions = _predict(predictor, events, query["value"]["input_format"])
    support_labels = np.asarray([e["reference_mmHg"] for e in support_events])
    latest = max(support_events, key=lambda e: e["reference_time_s"])["reference_mmHg"]
    predictions = {"population": base, "personal": personal_predictions,
                   "last_enrollment_reference": np.tile(latest, (len(events), 1)),
                   "enrollment_reference_mean": np.tile(support_labels.mean(0), (len(events), 1))}
    finite = np.isfinite(base).all(1) & np.isfinite(personal_predictions).all(1)
    usable = _ordered(base) & _ordered(personal_predictions)

    def summarize(mask):
        refs = mask & reference_available
        paired_finite, paired_usable = refs & finite, refs & usable
        n = int(mask.sum())
        reference_n = int(refs.sum())
        return {
            "attempted_events": n, "valid_reference_events": reference_n,
            "reference_unavailable_events": n - reference_n,
            "signal_unavailable_events": sum(e["waveform"] is None for i, e in enumerate(events) if mask[i]),
            "paired_finite_events": int(paired_finite.sum()),
            "paired_usable_events": int(paired_usable.sum()),
            "reading_availability_all_attempts": {
                k: float((_ordered(predictions[k]) & mask).sum() / n) for k in ("population", "personal")},
            "reading_availability_with_reference": {
                k: (float((_ordered(predictions[k]) & refs).sum() / reference_n) if reference_n else None)
                for k in ("population", "personal")},
            "paired_finite_metrics": {k: _scores(labels, p, paired_finite, protocol["participant_id"])
                                      for k, p in predictions.items()},
            "matched_usable_metrics": {k: _scores(labels, p, paired_usable, protocol["participant_id"])
                                       for k, p in predictions.items()},
            "reference_only_baselines": {k: _scores(labels, predictions[k], refs, protocol["participant_id"])
                                         for k in ("last_enrollment_reference", "enrollment_reference_mean")}}

    records = []
    cutoff = max(e["reference_time_s"] for e in support["events"])
    for i, e in enumerate(events):
        records.append({"event_id": e["event_id"], "reference_id": e["reference_id"],
                        "session_id": e["session_id"], "reference_mmHg": e["reference_mmHg"],
                        "seconds_since_enrollment": e["window_start_s"] - cutoff,
                        "unavailable_reason": e["unavailable_reason"],
                        "predictions_mmHg": {k: p[i].tolist() if np.isfinite(p[i]).all() else None
                                             for k, p in predictions.items()},
                        "reading_available": {k: bool(_ordered(p[i:i+1])[0])
                                              for k, p in predictions.items() if k in ("population", "personal")}})
    sessions = np.asarray([e["session_id"] for e in events])
    result = {"schema": "bp_personal_evaluation_v1", "scope": protocol["scope"],
              "personal_bundle_id": predictor.bundle_id, "protocol_sha256": object_hash(protocol),
              "support_sha256": support["hash"], "query_sha256": query["hash"],
              "reference_kind": protocol["reference_kind"],
              "overall": summarize(np.ones(len(events), dtype=bool)),
              "sessions": {s: summarize(sessions == s) for s in np.unique(sessions)}, "events": records,
              "limitations": ["Single-person descriptive evaluation; no population confidence interval.",
                              "Reference events remain clustered within sessions and a person.",
                              "Finite invalid BP outputs remain in paired_finite_metrics; usable metrics share one mask.",
                              "Declared time/person metadata and a frozen hash cannot prove an unobserved study procedure.",
                              "Cuff agreement does not establish greater accuracy than the cuff."]}
    output.mkdir(parents=True, mode=0o700, exist_ok=False)
    atomic_json(output / "report.json", result)
    return result
