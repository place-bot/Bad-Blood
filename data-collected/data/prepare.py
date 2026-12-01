"""Convert local wide acquisition CSVs in ZIP files into a lossless numeric NPZ."""

import argparse
import csv
from datetime import datetime
import hashlib
import io
import os
from pathlib import Path
import tempfile
import zipfile

import numpy as np

WAVE_HEADER = [f"{c}_{i}" for c in ("ECG", "PPG") for i in range(1250)]
STANDARD = [
    "subject_id",
    "recording",
    "segment_id",
    "timestamp_wall",
    "SBP",
    "DBP",
    "leadoff_samples",
]
EXPLICIT = [
    "subject_id",
    "segment_id",
    "cuff_reading_id",
    "timestamp_wall",
    "SBP",
    "DBP",
    "leadoff_samples",
]


def fingerprint(a):
    return hashlib.sha256(np.asarray(a, dtype="<f8").tobytes()).hexdigest()


def legacy_lookup(path):
    lookup = {}
    if path is None:
        return lookup
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        h = next(reader)
        wave_idx = [h.index(col) for col in WAVE_HEADER]
        for row in reader:
            key = (
                row[h.index("timestamp_wall")],
                fingerprint([row[i] for i in wave_idx]),
            )
            lookup.setdefault(key, set()).add(
                tuple(float(row[h.index(k)]) for k in ("SBP", "DBP"))
            )
    return lookup


def stable_clock(text):
    value = datetime.fromisoformat(text)
    if value.tzinfo is not None:
        return int(round(value.timestamp() * 1_000_000))
    # Treat the device's naive civil time as a local recording clock independent of host timezone.
    return int(round((value - datetime(1970, 1, 1)).total_seconds() * 1_000_000))


def prepare(archives, old_path, out):
    old = legacy_lookup(old_path)
    rows, waves = [], []
    seen = set()
    event = -1
    for archive in archives:
        with zipfile.ZipFile(archive) as z:
            members = sorted(
                n
                for n in z.namelist()
                if n.lower().endswith(".csv")
                and not n.startswith("__MACOSX/")
                and not Path(n).name.startswith("._")
            )
            if not members:
                raise ValueError(f"No acquisition CSVs in {archive.name}")
            for name in members:
                with io.TextIOWrapper(
                    z.open(name), encoding="utf-8-sig", newline=""
                ) as f:
                    reader = csv.reader(f)
                    h, data = next(reader), list(reader)
                if (
                    h[7:] != WAVE_HEADER
                    or h[:7] not in (STANDARD, EXPLICIT)
                    or not data
                ):
                    raise ValueError(
                        f"Unrecognized or empty acquisition table in {name}"
                    )
                if any(len(r) != len(h) for r in data):
                    raise ValueError(f"Wrong sample count in {name}")
                if len({r[0] for r in data}) != 1:
                    raise ValueError(
                        "Each source CSV must contain one stable subject code"
                    )
                if h[:7] == EXPLICIT:
                    group_col, schema = 2, "explicit_cuff"
                elif [int(r[1]) for r in data] == list(range(1, len(data) + 1)) and len(
                    {r[2] for r in data}
                ) < len(data):
                    group_col, schema = 2, "counter_order_reversed"
                else:
                    group_col, schema = 1, "recording"
                prior_group, prior_time, prior_ref = None, None, None
                for row in data:
                    subject, stamp = row[0], row[3]
                    tick = stable_clock(stamp)
                    if (subject, tick) in seen or (
                        prior_time is not None and tick - prior_time < 10_000_000
                    ):
                        raise ValueError(
                            "Duplicate or overlapping ten-second windows for this subject"
                        )
                    seen.add((subject, tick))
                    wave = np.asarray(row[7:], dtype="<f8").reshape(2, 1250)
                    ref = tuple(map(float, row[4:6]))
                    lead = int(row[6])
                    if (
                        not np.isfinite(wave).all()
                        or not np.isfinite(ref).all()
                        or ref[0] <= ref[1]
                        or not 0 <= lead <= 1250
                    ):
                        raise ValueError(
                            "Invalid waveform, pressure pair, or lead-off count"
                        )
                    if row[group_col] != prior_group:
                        event += 1
                        prior_group, prior_ref = row[group_col], ref
                    elif ref != prior_ref:
                        raise ValueError(
                            "Reference changes within one cuff block; reconcile the acquisition log"
                        )
                    prior_time = tick
                    historical = old.get((stamp, fingerprint(wave)), set())
                    conflict = any(y != ref for y in historical)
                    rows.append(
                        (
                            subject,
                            event,
                            tick,
                            ref,
                            lead,
                            float(np.median(wave[1])),
                            conflict,
                            bool(historical),
                            archive.name,
                            name,
                            schema,
                            tuple(row[:7]),
                        )
                    )
                    waves.append(wave)
    if not rows:
        raise ValueError("No waveform rows")
    fields = list(zip(*rows))
    data = dict(
        schema=np.array("nd_cuff_windows_v1"),
        fs_hz=np.array(125),
        channels=np.array(["ECG", "PPG"]),
        waves_raw=np.stack(waves),
        subject=np.array(fields[0]),
        event_id=np.array(fields[1], dtype=np.int64),
        start_us=np.array(fields[2], dtype=np.int64),
        bp=np.array(fields[3], dtype=np.float64),
        leadoff=np.array(fields[4], dtype=np.int64),
        ir_median=np.array(fields[5]),
        legacy_conflict=np.array(fields[6], bool),
        legacy_match=np.array(fields[7], bool),
        archive=np.array(fields[8]),
        filename=np.array(fields[9]),
        layout=np.array(fields[10]),
        original_metadata=np.array(fields[11]),
        legacy_checked=np.array(old_path is not None),
    )
    # Any disputed reference affects every window sharing that cuff measurement.
    for eid in np.unique(data["event_id"][data["legacy_conflict"]]):
        data["legacy_conflict"][data["event_id"] == eid] = True
    for s in np.unique(data["subject"]):
        ix = np.where(data["subject"] == s)[0]
        order = ix[np.argsort(data["start_us"][ix])]
        if np.any(np.diff(data["start_us"][order]) < 10_000_000):
            raise ValueError("Recording clocks overlap across files for one subject")
        seq = data["event_id"][order]
        runs = seq[np.r_[True, np.diff(seq) != 0]]
        if len(set(runs)) != len(runs):
            raise ValueError(
                "Cuff events interleave across files; reconcile identifiers"
            )
    out.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=out.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        with tmp.open("wb") as f:
            np.savez_compressed(f, **data)
        os.replace(tmp, out)
    finally:
        tmp.unlink(missing_ok=True)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive",
        type=Path,
        required=True,
        action="append",
        help="Repeat for different visits",
    )
    parser.add_argument(
        "--legacy", type=Path, help="Earlier hardware CSV for label provenance"
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    data = prepare(args.archive, args.legacy, args.out)
    print(
        f"Saved {len(data['bp'])} windows and {len(np.unique(data['event_id']))} cuff blocks to {args.out}"
    )
