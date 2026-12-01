"""Calibrate each person on their earliest 80% of cuff blocks and test on the rest."""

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
    sha,
    write_json,
    write_scores,
)


def fit_personal(features, population, reference, alpha):
    """One equally weighted row per enrollment cuff block. The intercept is unpenalized."""
    z = np.asarray(features, float)
    residual = np.asarray(reference, float) - np.asarray(population, float)
    if (
        z.ndim != 2
        or residual.shape != (len(z), 2)
        or not len(z)
        or not np.isfinite(alpha)
        or alpha <= 0
    ):
        raise ValueError("Invalid calibration data or ridge penalty")
    center = z.mean(0)
    centered = z - center
    intercept = residual.mean(0)
    gram = centered @ centered.T + alpha * np.eye(len(z))
    coef = centered.T @ np.linalg.solve(gram, residual - intercept)
    return center, intercept, coef


def apply_personal(features, population, center, intercept, coef):
    return population + intercept + (features - center) @ coef


def personalize(args, out):
    if args.enroll is not None and args.enroll < 1:
        raise ValueError("--enroll must be a positive number of cuff blocks")
    if not np.isfinite(args.alpha) or args.alpha <= 0:
        raise ValueError("--alpha must be finite and positive")
    d, groups, codes, coverage = load_data(args.data, args.quality)
    stats = []
    eligible = []
    for s in codes:
        items = [e for e in groups if e["s"] == s]
        # Whole cuff blocks, sorted by acquisition time in load_data().
        cutoff = (4 * len(items)) // 5 if args.enroll is None else args.enroll
        ok = 0 < cutoff < len(items)
        support, query = (items[:cutoff], items[cutoff:]) if ok else ([], [])
        stats.append(
            dict(
                subject=str(s),
                available_blocks=len(items),
                eligible=ok,
                train_blocks=len(support),
                test_blocks=len(query),
                train_event_ids=[e["eid"] for e in support],
                test_event_ids=[e["eid"] for e in query],
            )
        )
        if ok:
            eligible.append((str(s), support, query))
    report = dict(
        split_policy=(
            "chronological_80_20_per_person"
            if args.enroll is None
            else "chronological_fixed_enrollment"
        ),
        enrollment_blocks=args.enroll,
        ridge_alpha=args.alpha,
        coverage=coverage,
        dataset_sha256=sha(args.data),
        subjects=stats,
        eligible_subjects=len(eligible),
        planned_train_blocks=sum(x["train_blocks"] for x in stats),
        planned_test_blocks=sum(x["test_blocks"] for x in stats),
    )
    if args.check_only or not eligible:
        report["status"] = (
            "eligibility_only" if args.check_only else "no_eligible_subjects"
        )
        write_json(out / "eligibility.json", report)
        print(
            f"{len(eligible)} of {len(codes)} codes qualify: "
            f"{report['planned_train_blocks']} calibration blocks and "
            f"{report['planned_test_blocks']} later test blocks."
        )
        return
    if args.model is None:
        raise ValueError("--model is required for calibration with eligible subjects")
    model = LockedModel(args.model, args.adapter)
    weights = out / "personal_models"
    weights.mkdir()
    rows = []
    for num, (s, support, query) in enumerate(eligible, 1):
        if support[-1]["end"] > query[0]["begin"]:
            raise ValueError("Enrollment overlaps the test period")
        observations(d, support, model, args.batch)
        ref = np.array([e["ref"] for e in support])
        p = np.array([e["p"] for e in support])
        center, offset, coeff = fit_personal(
            np.array([e["z"] for e in support]), p, ref, args.alpha
        )
        filename = f"person_{num:03d}.npz"
        np.savez_compressed(
            weights / filename,
            feature_center=center,
            intercept=offset,
            coef=coeff,
            model_id=np.array(model.identity["model_id"]),
            subject=np.array(s),
            enrollment_event_ids=np.array([e["eid"] for e in support]),
            alpha=args.alpha,
        )
        observations(d, query, model, args.batch)
        base = np.array([e["p"] for e in query])
        features = np.array([e["z"] for e in query])
        methods = dict(
            population=base,
            personal_mean=np.repeat(ref.mean(0)[None, :], len(query), axis=0),
            bias_correction=base + offset,
            personal_ridge=apply_personal(features, base, center, offset, coeff),
        )
        for name, pred in methods.items():
            rows.extend(packed_rows(query, name, pred))
    report.update(
        status="evaluated",
        model=model.identity,
        units="mmHg",
        error="prediction minus cuff",
        event_metrics=write_scores(out, rows),
    )
    write_json(out / "metrics.json", report)
    print(
        f"Saved {len(eligible)} personal adapters. Scored {report['planned_test_blocks']} later cuff blocks."
    )


if __name__ == "__main__":
    a = parser(__doc__)
    a.add_argument(
        "--enroll",
        type=int,
        metavar="K",
        help="Override the per-person 80/20 split with exactly K earlier cuff blocks",
    )
    a.add_argument(
        "--alpha",
        type=float,
        default=1.0,
        help="Fixed positive ridge penalty in native feature units",
    )
    a.add_argument(
        "--check-only",
        action="store_true",
        help="Count eligible people without loading weights",
    )
    run_to_new_directory(a.parse_args(), personalize)
