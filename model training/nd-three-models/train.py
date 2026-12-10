"""Score the ND 80/20 window split, then refit the three-model deployment chain."""

import argparse
import csv
import json
import os
import shutil
import sys
from copy import copy, deepcopy
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
KIT = REPO / "final three model parameters"
sys.path.insert(0, str(KIT))
from bp_runtime.preprocessing import from_raw_125, normalize
from bp_runtime.release import BundlePredictor
from bp_training.collected_finetune import export, fit
from bp_training.io import digest

MODELS = ("ND-1 batch model", "ND-1+2 batch model", "ND-1+2+specific person model")
STAGE1_DIR = "01_nd1_batch"
STAGE2_DIR = "02_nd1_plus2_batch"
DEMO_CODE = "S001"
PERSONAL_DIR = "03_nd1_plus2_specific_person_S001"
BASE_ID = "v2-d18cf3efdaeb3d50"
SOURCE_REVISION = "28ae75565dd91de587a625db2e8791021f8e229b"
SEED = 20261210
PROCESSING = (
    "from_raw_125 with the source model filters and channelwise min-max; "
    "min-max on each exported channel as supplied; prior filtering unknown"
)


def read_field_data(path):
    with np.load(path, allow_pickle=False) as archive:
        if (archive["schema"].item() != "nd_cuff_windows_v2"
                or archive["channels"].tolist() != ["ECG", "PPG"]
                or archive["fs_hz"].item() != 125):
            raise ValueError("Expected the merged 125-Hz, ECG + PPG field-data archive")
        fields = ("waves", "bp", "subject", "event_id", "batch", "filename", "csv_data_row")
        data = {key: archive[key] for key in fields}
    count = len(data["subject"])
    if (data["waves"].shape != (count, 2, 1250) or data["bp"].shape != (count, 2)
            or any(data[k].shape != (count,) for k in fields[2:])):
        raise ValueError("The input arrays have inconsistent dimensions")
    if len(set(zip(data["filename"], data["csv_data_row"]))) != count:
        raise ValueError("Duplicate source rows in the field archive")
    if set(data["batch"]) != {"data1", "data2"} or not np.all(np.isfinite(data["bp"])):
        raise ValueError("Expected both field batches and finite reference pressures")
    if np.any(data["bp"][:, 0] <= data["bp"][:, 1]):
        raise ValueError("The systolic target must exceed the diastolic target")
    for cuff in np.unique(data["event_id"]):
        rows = data["event_id"] == cuff
        if (len(set(data["subject"][rows])) != 1 or len(set(data["batch"][rows])) != 1
                or not np.all(data["bp"][rows] == data["bp"][rows][0])):
            raise ValueError(f"Inconsistent code, batch or pressure within cuff event {cuff}")
    return data


def test_mask(subject):
    """Allocate 20% overall with seeded ties, then draw windows within each code."""
    codes, inverse, counts = np.unique(subject, return_inverse=True, return_counts=True)
    if np.any(counts < 2):
        raise ValueError("Each code needs a fitting window and a test window")
    target = (len(subject) + 4) // 5
    allocation = np.clip(counts // 5, 1, counts - 1)
    remaining = target - int(allocation.sum())
    if remaining < 0:
        raise ValueError("Too few windows for a person-stratified 80/20 split")
    # This is the random-window stream used in the original run.
    rng = np.random.default_rng(np.random.SeedSequence(SEED).spawn(1)[0])
    priority = np.lexsort((rng.random(len(codes)), -(counts / 5 - allocation)))
    for pos in priority:
        if remaining and allocation[pos] < counts[pos] - 1:
            allocation[pos] += 1
            remaining -= 1
    if remaining:
        raise ValueError("Could not allocate the test windows")
    mask = np.zeros(len(subject), dtype=bool)
    for pos in range(len(codes)):
        members = np.flatnonzero(inverse == pos)
        mask[rng.permutation(members)[:allocation[pos]]] = True
    return mask


def encode(base, data):
    waveforms = [from_raw_125(w) if batch == "data1" else normalize(w)
                 for w, batch in zip(data["waves"], data["batch"])]
    with torch.inference_mode():
        chunks = torch.split(torch.from_numpy(np.stack(waveforms)), 48)
        hidden = [base.model.head[:-1](base.model.body(x)).numpy() for x in chunks]
    return np.concatenate(hidden)


def cuff_examples(data, features, mask):
    """One observation per cuff, averaging only the features permitted by mask."""
    selected = np.flatnonzero(mask)
    if not len(selected):
        raise ValueError("An update needs at least one eligible cuff measurement")
    events = data["event_id"][selected]
    x, y = [], []
    for cuff in np.unique(events):
        rows = selected[events == cuff]
        x.append(features[rows].astype(np.float64).mean(axis=0))
        y.append(data["bp"][rows[0]])
    return np.stack(x), np.stack(y)


def head_predictions(base, features, weights):
    weight, bias = weights
    with torch.inference_mode():
        normalized = torch.nn.functional.linear(
            torch.as_tensor(features, dtype=torch.float32),
            torch.as_tensor(weight.T, dtype=torch.float32),
            torch.as_tensor(bias, dtype=torch.float32),
        )
    return normalized.numpy() * base.scale + base.center


def with_fitted_head(base, weights):
    parent = copy(base)
    parent.model = deepcopy(base.model).eval()
    weight, bias = weights
    with torch.no_grad():
        parent.model.head[-1].weight.copy_(torch.from_numpy(weight.T))
        parent.model.head[-1].bias.copy_(torch.from_numpy(bias))
    return parent


def error_row(name, predictions, reference, subject):
    error = predictions.astype(np.float64) - reference
    per_person = [error[subject == person] for person in np.unique(subject)]
    mae = np.mean([np.abs(e).mean(axis=0) for e in per_person], axis=0)
    rmse = np.mean([np.sqrt((e ** 2).mean(axis=0)) for e in per_person], axis=0)
    return dict(model=name, sbp_mae=mae[0], dbp_mae=mae[1], sbp_rmse=rmse[0], dbp_rmse=rmse[1])


def evaluate(base, data, features, test):
    train = ~test
    layer = base.model.head[-1]
    original = layer.weight.detach().numpy().T, layer.bias.detach().numpy()
    # Match the published batch shape for the original model's predictions.
    first = head_predictions(base, features, original)[test]
    second_weights = fit(base, *cuff_examples(data, features, train & (data["batch"] == "data2")))
    second = head_predictions(base, features[test], second_weights)
    parent = with_fitted_head(base, second_weights)
    subject = data["subject"]
    personal = np.empty_like(second)
    for code in np.unique(subject):
        weights = fit(parent, *cuff_examples(data, features, train & (subject == code)))
        mask = subject[test] == code
        personal[mask] = head_predictions(parent, features[test][mask], weights)
    return [error_row(name, pred, data["bp"][test], subject[test])
            for name, pred in zip(MODELS, (first, second, personal))]


def save_refit(parent, data, features, mask, dest, person, data_hash):
    x, y = cuff_examples(data, features, mask)
    training = dict(
        base_id=parent.bundle_id, base_manifest_sha256=digest(parent.root / "manifest.json"),
        method="FP32 final linear layer, ridge update with fixed penalty 1 and free intercept",
        source_revision=SOURCE_REVISION, nd_dataset_sha256=data_hash,
        cohort="data2" if person is None else person, model_name=MODELS[1 if person is None else 2],
        windows=int(mask.sum()), cuff_groups=len(y), study_codes=len(np.unique(data["subject"][mask])),
        input_preprocessing=PROCESSING,
        use="deployment refit on all eligible rows after evaluating separate split-trained copies",
    )
    export(parent, dest, x, y, training)


def run(path, out):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data = read_field_data(path)
    codes = np.unique(data["subject"]).tolist()
    if DEMO_CODE not in codes or any(not code.isalnum() for code in codes):
        raise ValueError("Expected alphanumeric study codes including the selected demo code")
    test = test_mask(data["subject"])
    base = BundlePredictor(KIT / STAGE1_DIR)
    if base.bundle_id != BASE_ID:
        raise ValueError("The original ND-1 release does not match the evaluation")
    hidden = encode(base, data)

    # The hold-out table is finalized before any full-data model is fitted.
    table = evaluate(base, data, hidden, test)
    with (out / "random-window-80-20.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(table[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)

    kit = out / "final three model parameters"
    kit.mkdir()
    for source in KIT.iterdir():
        if source.name == STAGE1_DIR or source.name == "bp_runtime":
            shutil.copytree(source, kit / source.name, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        elif source.name in {"compare.py", "display.html", "requirements.txt", "README.md"}:
            shutil.copyfile(source, kit / source.name)
    data_hash = digest(path)
    stage2 = kit / STAGE2_DIR
    save_refit(base, data, hidden, data["batch"] == "data2", stage2, None, data_hash)
    full_parent = BundlePredictor(stage2)
    others = out / "personal_models"
    others.mkdir()
    for code in codes:
        target = kit / PERSONAL_DIR if code == DEMO_CODE else others / code
        save_refit(full_parent, data, hidden, data["subject"] == code, target, code, data_hash)
    receipt = dict(
        seed=SEED, data_sha256=data_hash,
        test_indices_sha256=sha256(np.flatnonzero(test).astype("<i8").tobytes()).hexdigest(),
        study_codes=len(codes), fitting_windows=int((~test).sum()), test_windows=int(test.sum()),
        stage2_fitting_windows=int((~test & (data["batch"] == "data2")).sum()),
        nd1=base.bundle_id, nd1_plus2=full_parent.bundle_id, demo_code=DEMO_CODE,
        demo_personal=BundlePredictor(kit / PERSONAL_DIR).bundle_id,
    )
    (out / "run.json").write_text(json.dumps(receipt, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="Merged field recordings.npz")
    parser.add_argument("--out", required=True, type=Path, help="New local output directory")
    args = parser.parse_args()
    os.umask(0o077)
    dest = args.out.resolve()
    if dest.exists():
        parser.error("--out must be a new directory")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as staging:
        result = Path(staging) / "run"
        result.mkdir()
        run(args.data, result)
        result.rename(dest)
    print(dest / "random-window-80-20.csv")
    print(dest / "final three model parameters")


if __name__ == "__main__":
    main()
