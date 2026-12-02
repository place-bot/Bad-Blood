"""Small personal residual heads on frozen, normalized CNN features."""

from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .preprocessing import from_raw_125, normalize
from .release import sha256


def feature_runtime_hash():
    return sha256(Path(__file__))


def forward_features(model, waves):
    """Use the existing compact CNN; no architecture/state-dict change."""
    hidden = model.head[:-1](model.body(waves))
    return model.head[-1](hidden), F.normalize(hidden, dim=-1, eps=1e-8)


def predict_features(base, waves, input_format="filtered"):
    if base.manifest["architecture"] != "v1":
        raise ValueError("Personal residual heads require the compact v1 backbone")
    if input_format not in ("filtered", "raw125"):
        raise ValueError("Invalid input format")
    transform = from_raw_125 if input_format == "raw125" else normalize
    x = np.asarray(waves)
    if x.ndim != 3 or x.shape[1:] != (2, 1250) or not len(x):
        raise ValueError("Expected nonempty (N,2,1250) waves")
    with torch.inference_mode():
        p, z = forward_features(base.model, torch.from_numpy(np.stack([transform(w) for w in x])))
    return p.numpy() * base.scale + base.center, z.numpy()


def fit_residual_head(features, labels, predictions, ridge_lambda, shrinkage_events):
    z, y, p = [np.asarray(v, dtype=np.float64) for v in (features, labels, predictions)]
    if (z.ndim != 2 or not len(z) or y.shape != (len(z), 2) or p.shape != y.shape or
            z.shape[1] != 32 or not all(np.isfinite(v).all() for v in (z, y, p))):
        raise ValueError("Invalid residual-head support arrays")
    for value, positive in ((ridge_lambda, True), (shrinkage_events, False)):
        if (type(value) not in (int, float) or not np.isfinite(value) or
                (value <= 0 if positive else value < 0)):
            raise ValueError("Invalid residual-head regularization")
    mean = z.mean(0)
    centered = z - mean
    residual = y - p
    # A K x K solve keeps six-event fitting cheap and well conditioned.
    weights = centered.T @ np.linalg.solve(centered @ centered.T + ridge_lambda * np.eye(len(z)),
                                           residual - residual.mean(0))
    return {"feature_center": mean.tolist(), "weights": weights.tolist(),
            "offset_mmHg": (residual.sum(0) / (len(z) + shrinkage_events)).tolist()}


def apply_residual_head(features, predictions, head):
    return (np.asarray(predictions, dtype=np.float64) + np.asarray(head["offset_mmHg"]) +
            (np.asarray(features) - np.asarray(head["feature_center"])) @ np.asarray(head["weights"]))


def differentiable_adaptation(zs, residuals, zq, ridge_lambda, shrinkage_events):
    """Batched differentiable support-only fit used by episodic training."""
    mean = zs.mean(-2, keepdim=True)
    centered = zs - mean
    offset = residuals.sum(-2, keepdim=True) / (zs.shape[-2] + shrinkage_events)
    if ridge_lambda is None:
        return offset.expand(*zq.shape[:-1], 2)
    kernel = centered @ centered.transpose(-1, -2)
    kernel = kernel + ridge_lambda * torch.eye(zs.shape[-2], device=zs.device, dtype=zs.dtype)
    alpha = torch.linalg.solve(kernel, residuals - residuals.mean(-2, keepdim=True))
    return offset + ((zq - mean) @ centered.transpose(-1, -2)) @ alpha
