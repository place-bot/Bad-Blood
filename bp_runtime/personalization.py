"""Explicit personal offset loading; no enrollment labels or training imports."""

import json
from pathlib import Path

import numpy as np

from .release import BundlePredictor, sha256


def personal_runtime_hash():
    return sha256(Path(__file__))


class PersonalPredictor:
    """Bind a personal correction to an explicit base model, person and sensor setup.

    Identity is supplied by the operator, not inferred from physiological signals.
    As with the base predictor, finite but unordered BP is returned for offline
    scoring; the live service's existing output gate suppresses those readings.
    """

    def __init__(self, bundle, personal, participant_id, sensor_config_id, threads=1):
        self.base = BundlePredictor(bundle, threads=threads)
        self.root = Path(personal)
        self.manifest = json.loads((self.root / "manifest.json").read_text())
        m = self.manifest
        if (m.get("schema") != "bp_personal_release_v1" or
                m.get("runtime_sha256") != personal_runtime_hash() or
                set(m.get("sha256", {})) != {"adapter.json"}):
            raise ValueError("Incompatible personal release/runtime contract")
        if sha256(self.root / "adapter.json") != m["sha256"]["adapter.json"]:
            raise ValueError("Personal adapter hash mismatch")
        self.adapter = json.loads((self.root / "adapter.json").read_text())
        a = self.adapter
        expected = {"schema", "participant_id", "sensor_config_id", "base_manifest_sha256",
                    "protocol_sha256", "support_sha256", "input_format", "support_events",
                    "shrinkage_events", "offset_mmHg"}
        self.ridge = a.get("schema") == "bp_personal_ridge_v1"
        if self.ridge:
            from .adaptation import feature_runtime_hash
            expected |= {"ridge_lambda", "feature_runtime_sha256", "feature_center", "weights"}
            if (a.get("feature_runtime_sha256") != feature_runtime_hash() or
                    self.base.manifest["architecture"] != "v1" or
                    type(a.get("ridge_lambda")) not in (int, float) or
                    not np.isfinite(a["ridge_lambda"]) or a["ridge_lambda"] <= 0):
                raise ValueError("Invalid personal feature runtime or regularization")
            for name, shape in (("feature_center", (32,)), ("weights", (32, 2))):
                value = np.asarray(a.get(name), dtype=np.float64)
                if value.shape != shape or not np.isfinite(value).all():
                    raise ValueError("Invalid personal residual-head parameters")
        if (set(a) != expected or a.get("schema") not in ("bp_personal_offset_v1", "bp_personal_ridge_v1") or
                a.get("base_manifest_sha256") != sha256(self.base.root / "manifest.json")):
            raise ValueError("Personal adapter does not match the base bundle")
        if (type(a["support_events"]) is not int or a["support_events"] < 1 or
                a["input_format"] not in ("filtered", "raw125") or
                type(a["shrinkage_events"]) not in (int, float) or
                not np.isfinite(a["shrinkage_events"]) or a["shrinkage_events"] < 0):
            raise ValueError("Invalid personal enrollment metadata")
        for name in ("protocol_sha256", "support_sha256"):
            h = a[name]
            if not isinstance(h, str) or len(h) != 64 or any(c not in "0123456789abcdef" for c in h):
                raise ValueError("Invalid personal provenance hash")
        if not participant_id or a.get("participant_id") != participant_id:
            raise ValueError("Personal adapter participant mismatch")
        if not sensor_config_id or a.get("sensor_config_id") != sensor_config_id:
            raise ValueError("Personal adapter sensor configuration mismatch")
        self.offset = np.asarray(a["offset_mmHg"], dtype=np.float64)
        if self.offset.shape != (2,) or not np.isfinite(self.offset).all():
            raise ValueError("Invalid personal offset")
        self.bundle_id = "personal-" + sha256(self.root / "manifest.json")[:16]
        self.model_label = self.base.model_label + (" / personal residual head" if self.ridge else " / personal offset")

    def predict(self, waves, input_format="filtered"):
        if self.ridge:
            from .adaptation import predict_features, apply_residual_head
            predictions, features = predict_features(self.base, waves, input_format)
            result = apply_residual_head(features, predictions, self.adapter)
        else:
            result = self.base.predict(waves, input_format=input_format).astype(np.float64) + self.offset
        if not np.isfinite(result).all():
            raise ValueError("Nonfinite personal prediction")
        return result
