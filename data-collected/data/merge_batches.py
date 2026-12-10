"""Prepare the two ND field exports locally and preserve row-level screening evidence."""

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass, field
import hashlib
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from prepare import WAVE_HEADER, prepare


COMPACT_HEADER = ["subject", "recording", "segment", "blood_pressure"]
COMPACT = "compact_export"
REASONS = (
    "full_ecg_leadoff", "low_raw_ir", "invalid_cuff", "nonfinite_wave",
    "constant_ecg", "constant_ppg", "duplicate_wave", "conflicting_duplicate",
)


@dataclass
class Window:
    batch: str
    archive: str
    filename: str
    row: int
    block: int
    segment: int
    metadata: tuple
    wave: np.ndarray
    bp: tuple
    layout: str
    start_us: int = -1
    leadoff: int = -1
    ir_median: float = np.nan
    event_id: int = -1
    reasons: list = field(default_factory=list)

    @property
    def subject(self):
        return self.metadata[0]

    @property
    def status(self):
        if self.reasons:
            return "excluded"
        return "contact_qc_unavailable" if self.layout == COMPACT else "screened"


def read_first(path, temp):
    # Reuse the acquisition reader for its timestamp, BP and cuff-group checks.
    data = prepare([path], None, temp / "acquisition.npz")
    file_rows, file_blocks, segments = Counter(), Counter(), Counter()
    previous = {}
    for i, name in enumerate(data["filename"].tolist()):
        file_rows[name] += 1
        event = int(data["event_id"][i])
        if previous.get(name) != event:
            file_blocks[name] += 1
            previous[name] = event
        segments[event] += 1
        w = Window(
            "data1", path.name, name, file_rows[name], file_blocks[name],
            segments[event], tuple(data["original_metadata"][i].tolist()),
            data["waves_raw"][i], tuple(data["bp"][i]), str(data["layout"][i]),
            int(data["start_us"][i]), int(data["leadoff"][i]), float(data["ir_median"][i]),
        )
        if w.leadoff == 1250:
            w.reasons.append("full_ecg_leadoff")
        if w.ir_median < 1000:
            w.reasons.append("low_raw_ir")
        yield w


def read_second(path):
    header = COMPACT_HEADER + [c.lower() for c in WAVE_HEADER]
    with ZipFile(path) as archive:
        names = sorted(n for n in archive.namelist() if n.lower().endswith(".csv")
                       and "__MACOSX" not in Path(n).parts and not Path(n).name.startswith("._"))
        if not names or len(set(names)) != len(names):
            raise ValueError("Expected uniquely named compact CSV files")
        for name in names:
            with archive.open(name) as raw, io.TextIOWrapper(raw, encoding="utf-8-sig", newline="") as f:
                reader = csv.reader(f)
                if next(reader, None) != header:
                    raise ValueError(f"{name}: unexpected compact export header")
                previous, subject, refs, rows = (0, 0), None, {}, []
                for i, r in enumerate(reader, 1):
                    if len(r) != len(header) or not r[0].strip():
                        raise ValueError(f"{name}, data row {i}: malformed row")
                    rec, seg = int(r[1]), int(r[2])
                    if min(rec, seg) < 1 or (rec, seg) <= previous or subject not in (None, r[0]):
                        raise ValueError(f"{name}, data row {i}: inconsistent code or acquisition order")
                    previous, subject = (rec, seg), r[0]
                    try:
                        sbp, dbp = map(float, r[3].split("/"))
                    except ValueError:
                        sbp, dbp = np.nan, np.nan
                    # A recording has one cuff entry; any ambiguity holds the whole block.
                    pair = (sbp, dbp) if np.isfinite([sbp, dbp]).all() else None
                    refs.setdefault(rec, set()).add(pair)
                    wave = np.asarray(r[4:], dtype=np.float64).reshape(2, 1250)
                    w = Window("data2", path.name, name, i, rec, seg, tuple(r[:4]),
                               wave, (sbp, dbp), COMPACT)
                    if not np.isfinite(wave).all():
                        w.reasons.append("nonfinite_wave")
                    else:
                        for channel, reason in zip(wave, ("constant_ecg", "constant_ppg")):
                            if np.ptp(channel) == 0:
                                w.reasons.append(reason)
                    rows.append(w)
                if not rows:
                    raise ValueError(f"{name}: empty compact export")
                for w in rows:
                    sbp, dbp = w.bp
                    if len(refs[w.block]) != 1 or not np.isfinite(w.bp).all() or not sbp > dbp > 0:
                        w.reasons.append("invalid_cuff")
                    yield w


def index_rows(windows):
    events, copies = {}, defaultdict(list)
    for w in windows:
        key = (w.batch, w.filename, w.block)
        w.event_id = events.setdefault(key, len(events))
        wave = np.array(w.wave, dtype="<f8", copy=True)
        wave[wave == 0] = 0  # Canonicalize signed zero for numeric equality.
        copies[hashlib.sha256(wave.tobytes()).digest()].append(w)
    for group in copies.values():
        if len(group) < 2:
            continue
        if len({(w.subject, w.bp) for w in group}) != 1:
            for w in group:
                w.reasons.append("conflicting_duplicate")
        else:
            usable = [w for w in group if not w.reasons]
            for w in usable[1:]:
                w.reasons.append("duplicate_wave")
    return sum(len(g) - 1 for g in copies.values()), sum(
        len({w.batch for w in g}) > 1 for g in copies.values()
    )


def pack(path, windows):
    rows = [w for w in windows if not w.reasons]
    path.parent.mkdir(parents=True, exist_ok=True)
    # Keep the observed representation; only the acquisition export contains raw IR counts.
    np.savez_compressed(
        path, schema="nd_cuff_windows_v2", fs_hz=125, channels=["ECG", "PPG"],
        waves=np.asarray([w.wave for w in rows], dtype=np.float64).reshape(-1, 2, 1250),
        bp=np.asarray([w.bp for w in rows], dtype=np.float64).reshape(-1, 2),
        subject=np.array([w.subject for w in rows], dtype=str),
        event_id=np.array([w.event_id for w in rows], dtype=np.int64),
        start_us=np.array([w.start_us for w in rows], dtype=np.int64),
        leadoff=np.array([w.leadoff for w in rows], dtype=np.int64),
        ir_median=np.array([w.ir_median for w in rows], dtype=np.float64),
        batch=np.array([w.batch for w in rows], dtype=str),
        archive=np.array([w.archive for w in rows], dtype=str),
        filename=np.array([w.filename for w in rows], dtype=str),
        layout=np.array([w.layout for w in rows], dtype=str),
        csv_data_row=np.array([w.row for w in rows], dtype=np.int64),
        block_in_file=np.array([w.block for w in rows], dtype=np.int64),
        segment_in_block=np.array([w.segment for w in rows], dtype=np.int64),
        qc_status=np.array([w.status for w in rows], dtype=str),
        original_metadata=np.array(
            [w.metadata + ("",) * (7 - len(w.metadata)) for w in rows], dtype=str
        ).reshape(-1, 7),
    )


def inventory(rows):
    kept = [w for w in rows if not w.reasons]
    raw_count = sum(w.layout != COMPACT for w in rows)
    exclusions = {r: sum(r in w.reasons for w in rows) for r in REASONS}
    if not raw_count:
        exclusions["full_ecg_leadoff"] = exclusions["low_raw_ir"] = None

    def counts(items):
        return dict(windows=len(items), cuff_blocks=len({w.event_id for w in items}),
                    codes=len({w.subject for w in items}))

    return dict(received=counts(rows), retained=counts(kept),
                received_windows_with_raw_contact_fields=raw_count,
                screened_windows=sum(w.status == "screened" for w in kept),
                contact_qc_unavailable_windows=sum(w.status == "contact_qc_unavailable" for w in kept),
                exclusions=exclusions)


def write_outputs(data1, data2, out):
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as stage:
        temp = Path(stage)
        first, second = list(read_first(data1, temp)), list(read_second(data2))
        rows = first + second
        extra, across = index_rows(rows)
        pack(temp / "recordings.npz", rows)
        pack(temp / "data2" / "recordings.npz", second)
        with (temp / "window_audit.csv").open("w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["batch", "filename", "code", "csv_data_row", "event_id", "block_in_file",
                         "segment_in_block", "status", "reasons", "ecg_peak_to_peak", "ppg_peak_to_peak",
                         "leadoff_samples", "raw_ir_median"])
            for w in rows:
                spans = np.ptp(w.wave, axis=1)
                wr.writerow([w.batch, w.filename, w.subject, w.row, w.event_id, w.block, w.segment,
                             w.status, "|".join(w.reasons), *spans,
                             w.leadoff if w.leadoff >= 0 else "", w.ir_median if np.isfinite(w.ir_median) else ""])
        by_file = defaultdict(list)
        for w in rows:
            by_file[w.batch, w.filename].append(w)
        with (temp / "file_summary.csv").open("w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["batch", "filename", "received", "retained", "retained_blocks", "excluded_data_rows"])
            for (batch, name), items in by_file.items():
                inv = inventory(items)
                wr.writerow([batch, name, len(items), inv["retained"]["windows"], inv["retained"]["cuff_blocks"],
                             " ".join(str(w.row) for w in items if w.reasons)])
        summary = dict(data1=inventory(first), data2=inventory(second), combined=inventory(rows),
                       extra_exact_waveform_copies=extra, waveforms_shared_by_both_batches=across,
                       subject_codes_shared_by_both_batches=len({w.subject for w in first} & {w.subject for w in second}))
        (temp / "aggregate.json").write_text(json.dumps(summary, indent=2) + "\n")
        for rel in ("data2/recordings.npz", "window_audit.csv", "file_summary.csv", "aggregate.json", "recordings.npz"):
            (out / rel).parent.mkdir(parents=True, exist_ok=True)
            os.replace(temp / rel, out / rel)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data1", type=Path, required=True, help="First acquisition ZIP")
    p.add_argument("--data2", type=Path, required=True, help="Second compact export ZIP")
    p.add_argument("--out", type=Path, required=True, help="Restricted output directory")
    a = p.parse_args()
    os.umask(0o077)
    print(json.dumps(write_outputs(a.data1, a.data2, a.out)["combined"], indent=2))
