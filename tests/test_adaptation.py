"""Support-only head fitting and differentiable episodic training contracts."""

import tempfile
from pathlib import Path
import unittest

import numpy as np
import torch

from bp_runtime.adaptation import (fit_residual_head, apply_residual_head,
                                   differentiable_adaptation, forward_features)
from bp_runtime.models import make_model
from bp_training.meta_train import development_groups, episode_scores, train_adaptive
from bp_training.io import code_provenance
from bp_training.config import Config


class AdaptationTests(unittest.TestCase):
    def test_numpy_torch_fit_parity_and_finite_gradients(self):
        rng = np.random.default_rng(8)
        z = rng.normal(size=(9, 32))
        p = rng.normal(size=(9, 2)) + [120, 70]
        y = p[:6] + rng.normal(size=(6, 2))*5
        head = fit_residual_head(z[:6], y, p[:6], .1, 3.)
        expected = apply_residual_head(z[6:], p[6:], head)
        features = torch.tensor(z[None], requires_grad=True)
        residual = torch.tensor((y-p[:6])[None], requires_grad=True)
        correction = differentiable_adaptation(features[:, :6], residual, features[:, 6:], .1, 3.)
        np.testing.assert_allclose(correction.detach().numpy()[0]+p[6:], expected, atol=1e-10)
        correction.square().mean().backward()
        self.assertTrue(torch.isfinite(features.grad).all())
        self.assertTrue(torch.isfinite(residual.grad).all())
        for value in (0, -1, float("nan")):
            with self.assertRaises(ValueError):
                fit_residual_head(z[:6], y, p[:6], value, 3.)

    def test_constant_features_reduce_to_offset(self):
        z = np.ones((6, 32))
        p = np.tile([120., 70.], (6, 1))
        head = fit_residual_head(z, p+[9, 6], p, .1, 3.)
        np.testing.assert_allclose(head["weights"], 0)
        np.testing.assert_allclose(apply_residual_head(z, p, head), p+[6, 4])

    def test_backbone_prediction_parity_and_batchnorm_not_updated(self):
        torch.set_num_threads(1)
        model = make_model("v1").eval()
        x = torch.randn(6, 2, 1250)
        before = {k: v.clone() for k, v in model.named_buffers()}
        p, z = forward_features(model, x)
        torch.testing.assert_close(p, model(x))
        self.assertEqual(z.shape, (6, 32))
        p.sum().backward()
        for k, v in model.named_buffers():
            torch.testing.assert_close(v, before[k])

    def test_group_split_and_query_label_isolation(self):
        subjects = np.repeat(["a", "b", "c", "d"], 12)
        tune, check = development_groups(subjects, np.arange(48))
        self.assertFalse(set(tune) & set(check))
        p = np.tile([120., 70.], (12, 1))
        z = np.ones((12, 32))
        y = p + [10, 5]
        settings = [dict(method="ridge", shrinkage_events=0., ridge_lambda=.1)]
        scores = episode_scores(y, p, z, subjects[:12], settings, repeats=1)[0]
        np.testing.assert_allclose(scores, 0)
        query = np.random.default_rng(20261104).permutation(12)[6:]
        y[query] += [20, 10]
        changed = episode_scores(y, p, z, subjects[:12], settings, repeats=1)[0]
        np.testing.assert_allclose(changed[0, 0], [20, 10])

    def test_one_epoch_training_preserves_checkpoint_and_bn_contract(self):
        torch.set_num_threads(1)
        rng = np.random.default_rng(4)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            waves = rng.random((80, 2, 1250), dtype=np.float32)
            np.save(root / "waves.npy", waves)
            model = make_model("v1")
            cp = {"schema": "bp_checkpoint_v1", "config": Config(device="cpu").to_dict(),
                  "fingerprint": "synthetic", "dataset_hash": "synthetic-data", "code": code_provenance(),
                  "model": model.state_dict(), "center": [120., 70.], "scale": [20., 10.]}
            subjects = np.repeat(["train-a", "train-b", "tune", "check"], 20)
            labels = np.column_stack((rng.normal(120, 10, 80), rng.normal(70, 5, 80))).astype("float32")
            audit = {"manifest": {"files": {"waves": {"path": str(root / "waves.npy")}}},
                     "hash": "synthetic-data", "subjects": subjects, "labels": labels,
                     "indices": {"train": np.arange(40), "validation": np.arange(40, 80)}}
            result = train_adaptive(cp, audit, ["tune"], root / "trained", "ridge", torch.device("cpu"), epochs=1)
            self.assertIn("adaptation_training", result)
            self.assertNotIn("optimizer", result)
            for name, value in model.named_buffers():
                torch.testing.assert_close(result["model"][name], value)


if __name__ == "__main__":
    unittest.main()
