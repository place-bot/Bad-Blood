"""Display three frozen ECG + PPG models on the same saved window or acquisition feed."""

import argparse
from collections import deque
import csv
from datetime import datetime
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
from bp_runtime.preprocessing import from_raw_125, normalize
from bp_runtime.release import BundlePredictor, sha256

ROOT = Path(__file__).resolve().parent
MODELS = (("ND-1 batch model", "01_nd1_batch"), ("ND-1+2 batch model", "02_nd1_plus2_batch"),
          ("ND-1+2+specific person model", "03_nd1_plus2_specific_person_S001"))


class ThreeModels:
    def __init__(self, threads=1):
        self.models = [(label, BundlePredictor(ROOT / name, threads)) for label, name in MODELS]
        for (_, parent), (_, child) in zip(self.models, self.models[1:]):
            source = child.manifest["training"]
            if (source["base_id"] != parent.bundle_id or
                    source["base_manifest_sha256"] != sha256(parent.root / "manifest.json")):
                raise ValueError("Model bundles do not form the declared ND-1 to ND-1+2 to personal chain")

    def predict(self, ecg_ppg, mode):
        """Input is [ECG, PPG] x 1250 at 125 Hz. No cuff values are consumed."""
        if mode not in ("raw125", "exported"):
            raise ValueError("Specify raw125 or exported for an acquisition callback")
        x = from_raw_125(ecg_ppg) if mode == "raw125" else normalize(ecg_ppg)
        results = []
        for label, model in self.models:
            sbp, dbp = model.predict(x[None, :, :], "filtered")[0]
            results.append(dict(model=label, SBP=float(sbp), DBP=float(dbp), units="mmHg"))
        return results


def selected_index(row, size):
    index = (size - 1) if row == "last" else (int(row) - 1)
    if not 0 <= index < size:
        raise ValueError(f"Requested window is outside the {size} available windows")
    return index


def choose_mode(detected, forced):
    if forced != "auto":
        return forced
    if detected is None:
        raise ValueError("The sample representation is unknown. Specify --format raw125 or exported.")
    return detected


def load_npz(path, row, forced):
    with np.load(path, allow_pickle=False) as data:
        if "waves" in data:
            key = "waves"
        elif "waves_raw" in data:
            key = "waves_raw"
        else:
            raise ValueError("Expected a field NPZ or a public fixture with a waveform array")
        if "channels" in data and list(data["channels"]) != ["ECG", "PPG"]:
            raise ValueError("Expected ECG followed by PPG")
        if "fs_hz" in data and data["fs_hz"].item() != 125:
            raise ValueError("Expected 125 Hz")
        waves = data[key]
        i = selected_index(row, len(waves))
        if "batch" in data:
            rep = {"data1":"raw125", "data2":"exported"}.get(str(data["batch"][i]))
        elif key == "waves_raw":
            rep = "raw125"
        elif "predictions" in data or ("schema" in data and str(data["schema"]) == "nd_compact_all_source_windows_v1"):
            rep = "exported"
        else:
            rep = None
        return waves[i], choose_mode(rep, forced), f"Saved window {i + 1} of {len(waves)}"


def load_csv(path, row, forced):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, [])
        keys = {v.lower():i for i, v in enumerate(header)}
        if "ecg_raw" in keys and "ppg_raw" in keys:
            if row != "last":
                raise ValueError("Continuous CSV input uses the latest complete 1,250 samples")
            block = deque(maxlen=1250)
            count = 0
            for r in reader:
                if len(r) == len(header) and r[-1].strip():
                    time = float(r[keys["time_s"]]) if "time_s" in keys else None
                    block.append((float(r[keys["ecg_raw"]]), float(r[keys["ppg_raw"]]), time))
                    count += 1
            if len(block) != 1250:
                raise ValueError(f"Waiting for a full window ({len(block)} of 1,250 samples)")
            if "time_s" in keys:
                times = np.array([entry[2] for entry in block])
                dt = np.diff(times)
                if not np.isfinite(dt).all() or np.any(dt <= 0) or not 9.8 <= times[-1] - times[0] <= 10.2:
                    raise ValueError("The latest 1,250 samples do not form a 10-second increasing time sequence")
            wave = np.array([(v[0], v[1]) for v in block], dtype=float).T
            return wave, choose_mode("raw125", forced), f"Samples {count-1249} through {count}"
        columns = []
        for ch in ("ecg", "ppg"):
            for j in range(1250):
                pos = keys.get(f"{ch}_{j}", keys.get(f"{ch}_{j:04d}"))
                if pos is None:
                    raise ValueError("Waiting for a complete dual-signal acquisition CSV header")
                columns.append(pos)
        selected, count = None, 0
        desired = None if row == "last" else int(row)
        for r in reader:
            if len(r) != len(header) or not r[columns[-1]].strip():
                continue
            count += 1
            if desired is None or desired == count:
                selected = r
        if selected is None:
            raise ValueError("Requested complete ECG/PPG window is not yet available")
        if "fs_hz" in keys and float(selected[keys["fs_hz"]]) != 125:
            raise ValueError("Expected ECG and PPG sampled at 125 Hz")
        rep = None
        if "leadoff_samples" in keys:
            rep = "raw125"
            if int(selected[keys["leadoff_samples"]]) == 1250:
                raise ValueError("ECG contact flag is active throughout this window")
        elif "blood_pressure" in keys or "fs_hz" in keys:
            rep = "exported"
        wave = np.array([selected[i] for i in columns], dtype=float).reshape(2, 1250)
        if rep == "raw125" and np.median(wave[1]) < 1000:
            raise ValueError("Raw optical level is below the acquisition screening threshold")
        return wave, choose_mode(rep, forced), f"Recorded window {count if desired is None else desired} of {count}"


class Input:
    def __init__(self, models, path, row, fmt):
        self.models, self.path, self.row, self.fmt = models, path, row, fmt
        self.key, self.result = None, None

    def read(self):
        path = self.path or (ROOT / "01_nd1_batch/golden.npz")
        try:
            stat = path.stat()
            key = stat.st_mtime_ns, stat.st_size
            if key != self.key:
                reader = load_csv if path.suffix.lower() == ".csv" else load_npz
                wave, mode, description = reader(path, self.row, self.fmt)
                source = "Public example" if self.path is None else "Acquisition file"
                self.result = dict(source=source, window=description, input_format=mode,
                                   updated=datetime.fromtimestamp(stat.st_mtime).astimezone().isoformat(timespec="seconds"),
                                   results=self.models.predict(wave, mode))
                self.key = key
            return self.result
        except (OSError, ValueError, KeyError, EOFError) as error:
            self.key = None
            return dict(error=str(error))


def serve(source, port):
    html = (ROOT / "display.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path = urlsplit(self.path).path
            if path == "/":
                body, mime = html, "text/html; charset=utf-8"
            elif path == "/readings":
                body, mime = json.dumps(source.read(), allow_nan=False).encode(), "application/json"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            return

    with HTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"Three-model display: http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, help="Saved or growing acquisition CSV, or an ND NPZ; default: public example")
    p.add_argument("--row", default="last", help="One-based window index or last")
    p.add_argument("--format", choices=("auto", "raw125", "exported"), default="auto")
    p.add_argument("--serve", action="store_true", help="Show the three estimates in the local browser")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--threads", type=int, choices=(1,2,4), default=1)
    args = p.parse_args()
    if args.row != "last" and (not args.row.isdigit() or int(args.row) < 1):
        p.error("--row must be a positive window number or last")
    source = Input(ThreeModels(args.threads), args.input, args.row, args.format)
    if args.serve:
        serve(source, args.port)
    else:
        result = source.read()
        if "error" in result:
            p.exit(1, result["error"] + "\n")
        print(f"{result['source']} | {result['window']} | {result['input_format']}")
        print(f"{'Model':<33}{'SBP':>9}{'DBP':>9}  mmHg")
        for r in result["results"]:
            print(f"{r['model']:<33}{r['SBP']:>9.1f}{r['DBP']:>9.1f}")
