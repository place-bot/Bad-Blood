"""Prepare the official VitalDB subsets outside Git using the frozen V1 converter.

Run on a CPU compute node. Extract one MATLAB file at a time and remove only
that temporary extraction after conversion, keeping the source ZIP intact.
"""

import argparse
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import tempfile
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from bp_training.data import build_manifest, validate_manifest
from bp_training.io import atomic_json, digest
from bp_training.trainer import external_output


def prepare(archive, output, manifest):
    output = external_output(output)
    manifest = external_output(manifest)
    output.mkdir(parents=True, exist_ok=True)
    if manifest.exists():
        validate_manifest(manifest)
        print(f"Existing manifest verified: {manifest}", flush=True)
        return
    v1 = ROOT / "model training/PulseDB-based Model-V1"
    sys.path.insert(0, str(v1))
    spec = importlib.util.spec_from_file_location("v1_prepare", v1 / "prepare.py")
    converter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(converter)
    converter.DATA = output
    mapping = {"VitalDB_Train_Subset.mat": "train",
               "VitalDB_CalFree_Test_Subset.mat": "test",
               "VitalDB_AAMI_Test_Subset.mat": "aami"}
    with zipfile.ZipFile(archive) as source:
        for basename, name in mapping.items():
            members = [m for m in source.infolist() if Path(m.filename).name == basename]
            if len(members) != 1:
                raise ValueError(f"Expected exactly one {basename} in archive")
            if (output / name / "complete.json").exists():
                continue
            # Space for this extraction, all prepared arrays, and a small reserve.
            needed = members[0].file_size + 6 * 1024**3
            if shutil.disk_usage(output).free < needed:
                raise RuntimeError(f"Need at least {needed / 1024**3:.1f} GiB free for {basename}")
            with tempfile.TemporaryDirectory(prefix="extract-", dir=output) as temp:
                target = Path(temp) / basename
                print(f"Extracting {basename}", flush=True)
                with source.open(members[0]) as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst, 8 * 1024**2)
                converter.convert(target, name)
    # Keep the exact existing participant assignment, rather than creating a new split.
    split = json.loads((ROOT / "data/PulseDB/split.json").read_text())
    participants = set(np.load(output / "train/subjects.npy").tolist())
    if set(split["train"] + split["validation"]) != participants:
        raise ValueError("Source participants differ from the frozen development split")
    atomic_json(output / "split.json", split)
    print("Hashing source archive and auditing prepared data", flush=True)
    atomic_json(output / "source.json", {
        "url": "https://www.kaggle.com/datasets/weinanwangrutgers/pulsedb-balanced-training-and-testing",
        "archive": str(archive.resolve()), "sha256": digest(archive),
        "converter_sha256": digest(v1 / "prepare.py"),
        "subsets": mapping,
    })
    build_manifest(output / "train", manifest, output / "split.json",
                   [output / "test/subjects.npy", output / "aami/subjects.npy"],
                   source="PulseDB-official-VitalDB-subsets")
    print(f"Prepared and audited: {manifest}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.archive, args.output, args.manifest)
