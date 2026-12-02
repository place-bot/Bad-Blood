"""One-person reference events with explicit clocks, context and file integrity.

    A row is one reference event, never one of many overlapping windows assigned
    the same cuff label. This does not invent chronology for legacy PulseDB rows.
"""

import json
import math
from pathlib import Path

import numpy as np

from .io import digest, object_hash


def _text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")
    return value


def _number(value, name):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{name} must be finite numeric seconds/values")
    return value


def read_protocol(path):
    p = json.loads(Path(path).read_text())
    fields = {"schema", "scope", "participant_id", "sensor_config_id", "base_manifest_sha256",
              "support_events", "shrinkage_events", "min_query_gap_seconds", "require_new_session",
              "max_pairing_delay_seconds", "reference_kind"}
    if p.get("schema") == "bp_personal_protocol_v2":
        fields |= {"method", "ridge_lambda"}
        if p.get("method") != "ridge" or _number(p.get("ridge_lambda"), "ridge_lambda") <= 0:
            raise ValueError("Residual-head protocol requires positive ridge_lambda")
    if set(p) != fields or p["schema"] not in ("bp_personal_protocol_v1", "bp_personal_protocol_v2"):
        raise ValueError("Invalid personal protocol fields/schema")
    if p["scope"] not in ("development", "prospective"):
        raise ValueError("Personal protocol scope must be development or prospective")
    for name in ("participant_id", "sensor_config_id"):
        _text(p[name], name)
    h = p["base_manifest_sha256"]
    if not isinstance(h, str) or len(h) != 64 or any(c not in "0123456789abcdef" for c in h):
        raise ValueError("Invalid base manifest SHA-256")
    if type(p["support_events"]) is not int or p["support_events"] < 1:
        raise ValueError("support_events must be a positive integer")
    for name in ("shrinkage_events", "min_query_gap_seconds", "max_pairing_delay_seconds"):
        if _number(p[name], name) < 0:
            raise ValueError(f"{name} must be nonnegative")
    if type(p["require_new_session"]) is not bool:
        raise ValueError("require_new_session must be boolean")
    if p["reference_kind"] not in ("cuff", "arterial_window"):
        raise ValueError("Unsupported reference kind")
    return p


def read_events(path, protocol):
    """Validate all attempts, including unavailable signals/references.

    Times use one declared clock in seconds (UTC epoch for new recordings, or a
    single identified source-record clock). Context covers every sample used by
    preprocessing. Waveform paths are relative to this JSON or absolute.
    """
    path = Path(path)
    value = json.loads(path.read_text())
    fields = {"schema", "participant_id", "sensor_config_id", "clock_id",
              "input_format", "reference_kind", "events"}
    if set(value) != fields or value["schema"] != "bp_personal_events_v1":
        raise ValueError("Invalid personal event fields/schema")
    for key in ("participant_id", "sensor_config_id", "reference_kind"):
        if value[key] != protocol[key]:
            raise ValueError(f"Event {key} does not match the protocol")
    _text(value["clock_id"], "clock_id")
    if value["input_format"] not in ("filtered", "raw125"):
        raise ValueError("Unsupported event input_format")
    if not isinstance(value["events"], list) or not value["events"]:
        raise ValueError("Event set must be nonempty")
    event_ids, refs, hashes, recording_sessions = set(), set(), set(), {}
    events = []
    for original in value["events"]:
        e = dict(original)
        expected = {"event_id", "reference_id", "session_id", "recording_id",
                    "window_start_s", "window_end_s", "context_start_s", "context_end_s",
                    "reference_time_s", "reference_mmHg", "waveform", "unavailable_reason"}
        if set(e) != expected:
            raise ValueError("Invalid event fields; one explicitly timed reference event is required")
        for name in ("event_id", "reference_id", "session_id", "recording_id"):
            _text(e[name], name)
        if e["event_id"] in event_ids or e["reference_id"] in refs:
            raise ValueError("Duplicate event or reference ID; do not multiply cuff labels")
        event_ids.add(e["event_id"])
        refs.add(e["reference_id"])
        previous_session = recording_sessions.setdefault(e["recording_id"], e["session_id"])
        if previous_session != e["session_id"]:
            raise ValueError("A recording cannot be relabeled as multiple sessions")
        for name in ("window_start_s", "window_end_s", "context_start_s", "context_end_s",
                     "reference_time_s"):
            _number(e[name], name)
        start, end = e["window_start_s"], e["window_end_s"]
        if (not math.isclose(end - start, 10., abs_tol=1e-6, rel_tol=0) or
                not e["context_start_s"] <= start < end <= e["context_end_s"]):
            raise ValueError("Expected a ten-second window contained in its preprocessing context")
        if e["context_end_s"] != end:
            raise ValueError("Preprocessing must not use samples after the prediction window")
        delay = e["reference_time_s"] - end
        if not 0 <= delay <= protocol["max_pairing_delay_seconds"]:
            raise ValueError("Reference timing is outside the declared pairing interval")
        if e["context_end_s"] > e["reference_time_s"]:
            raise ValueError("Preprocessing context extends beyond the reference event")
        y = e["reference_mmHg"]
        if y is not None:
            if (not isinstance(y, list) or len(y) != 2 or
                    any(type(n) not in (int, float) or not math.isfinite(n) for n in y) or
                    not y[0] > y[1] > 0):
                raise ValueError("Invalid reference BP; expected finite SBP > DBP > 0")
        wave = e["waveform"]
        if y is None or wave is None:
            _text(e["unavailable_reason"], "unavailable_reason")
        elif e["unavailable_reason"] is not None:
            raise ValueError("Available events must not have an unavailable reason")
        if wave is not None:
            if not isinstance(wave, dict) or set(wave) != {"path", "sha256"}:
                raise ValueError("Waveform requires path and SHA-256")
            wave_path = (path.parent / _text(wave["path"], "waveform path")).resolve()
            if digest(wave_path) != wave["sha256"]:
                raise ValueError("Event waveform hash mismatch")
            if wave["sha256"] in hashes:
                raise ValueError("Repeated waveform assigned to different reference events")
            hashes.add(wave["sha256"])
            x = np.load(wave_path, allow_pickle=False)
            if (x.shape != (2, 1250) or x.dtype.kind not in "fi" or
                    not np.isfinite(x).all() or np.any(np.ptp(x, axis=1) < 1e-8)):
                raise ValueError("Event waveform must contain finite, nonflat ECG/PPG (2,1250)")
            e["waveform_path"] = wave_path
        events.append(e)
    events.sort(key=lambda e: e["context_start_s"])
    if any(a["context_end_s"] > b["context_start_s"] for a, b in zip(events, events[1:])):
        raise ValueError("Reference events have overlapping waveform/preprocessing context")
    return {"value": value, "hash": object_hash(value), "events": events,
            "waveform_hashes": hashes}


def usable_support(audit, protocol):
    events = [e for e in audit["events"] if e["waveform"] is not None and e["reference_mmHg"] is not None]
    if len(events) != protocol["support_events"]:
        raise ValueError("Enrollment must contain exactly the declared number of usable reference events")
    return events


def validate_query(support, query, protocol):
    if any(support["value"][k] != query["value"][k] for k in
           ("clock_id", "input_format", "reference_kind", "participant_id", "sensor_config_id")):
        raise ValueError("Support/query acquisition contracts or clocks differ")
    for key in ("event_id", "reference_id"):
        if {e[key] for e in support["events"]} & {e[key] for e in query["events"]}:
            raise ValueError("Support/query reuse an event or reference")
    if support["waveform_hashes"] & query["waveform_hashes"]:
        raise ValueError("Support/query reuse waveform data")
    if protocol["require_new_session"]:
        for key in ("session_id", "recording_id"):
            if {e[key] for e in support["events"]} & {e[key] for e in query["events"]}:
                raise ValueError("Query requires new sessions and recordings")
    cutoff = max(max(e["context_end_s"], e["reference_time_s"]) for e in support["events"])
    if min(e["context_start_s"] for e in query["events"]) < cutoff + protocol["min_query_gap_seconds"]:
        raise ValueError("Query must occur after enrollment and the declared time gap, including filter context")
