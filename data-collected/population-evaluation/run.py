"""Batch evaluation of a frozen population model against cuff readings."""

from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from workflow import (
    LockedModel,
    load_data,
    observations,
    packed_rows,
    parser,
    run_to_new_directory,
    scores,
    sha,
    write_json,
    write_scores,
)


def evaluate(args, out):
    if args.model is None:
        raise ValueError("--model is required for population evaluation")
    d, groups, _, counts = load_data(args.data, args.quality)
    if not groups:
        raise ValueError("No cuff blocks pass the selected quality rules")
    model = LockedModel(args.model, args.adapter)
    observations(d, groups, model, args.batch)
    rows = packed_rows(groups, "population", [e["p"] for e in groups])
    block = write_scores(out, rows)
    ix = np.concatenate([e["ix"] for e in groups])
    window = scores(
        d["bp"][ix], np.concatenate([e["wp"] for e in groups]), d["subject"][ix]
    )
    write_json(
        out / "metrics.json",
        dict(
            model=model.identity,
            dataset_sha256=sha(args.data),
            coverage=counts,
            units="mmHg",
            error="prediction minus cuff",
            event_metrics=block,
            window_metrics_secondary=window,
        ),
    )
    print(f"Scored {len(groups)} cuff blocks from {counts['retained_codes']} codes.")


if __name__ == "__main__":
    a = parser(__doc__).parse_args()
    run_to_new_directory(a, evaluate)
