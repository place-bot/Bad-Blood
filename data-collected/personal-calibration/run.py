"""Chronological, per-person ridge calibration on frozen waveform features."""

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
    if args.enroll < 1 or not np.isfinite(args.alpha) or args.alpha <= 0:
        raise ValueError("Enrollment and ridge alpha must be positive")
    d, groups, codes, coverage = load_data(args.data, args.quality)
    stats = []
    eligible = []
    for s in codes:
        items = [e for e in groups if e["s"] == s]
        ok = len(items) > args.enroll
        stats.append(
            dict(
                subject=str(s),
                available_blocks=len(items),
                eligible=ok,
                test_blocks=max(0, len(items) - args.enroll),
            )
        )
        if ok:
            eligible.append((str(s), items))
    report = dict(
        enrollment_blocks=args.enroll,
        ridge_alpha=args.alpha,
        coverage=coverage,
        dataset_sha256=sha(args.data),
        subjects=stats,
        eligible_subjects=len(eligible),
        planned_test_blocks=sum(x["test_blocks"] for x in stats),
    )
    if args.check_only or not eligible:
        report["status"] = (
            "eligibility_only" if args.check_only else "no_eligible_subjects"
        )
        write_json(out / "eligibility.json", report)
        print(
            f"{len(eligible)} of {len(codes)} codes have {args.enroll} enrollment blocks plus a later test block."
        )
        return
    if args.model is None:
        raise ValueError("--model is required for calibration with eligible subjects")
    model = LockedModel(args.model, args.adapter)
    weights = out / "personal_models"
    weights.mkdir()
    rows = []
    for num, (s, items) in enumerate(eligible, 1):
        support, query = items[: args.enroll], items[args.enroll :]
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
        "--enroll", type=int, default=6, help="Distinct earlier cuff blocks per person"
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
