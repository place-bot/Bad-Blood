"""Matched exploratory episodes, complete seeds and leakage-sensitive controls."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from bp_training.io import atomic_json
from bp_training.personal_compare import episode_indices, load_predictions, run_random_protocol


class PersonalCompareTests(unittest.TestCase):
    def setUp(self):
        self.subjects = np.repeat(["a", "b", "c"], 12)
        self.labels = np.column_stack((110 + np.arange(36) % 12, 65 + np.arange(36) % 5)).astype(float)
        self.predictions = {"A": np.stack([self.labels - [10., 5.]] * 3),
                            "E": np.stack([self.labels - [20., 10.]] * 3)}

    def test_shared_disjoint_pool_and_determinism(self):
        report, scores, episodes, people = run_random_protocol(self.labels, self.predictions, self.subjects,
                                                              repeats=3, bootstrap=20)
        self.assertEqual(report["participants"], 3)
        for e in episodes:
            self.assertEqual(len(e["support_indices"]), 6)
            self.assertEqual(len(e["query_indices"]), 6)
            self.assertFalse(set(e["support_indices"]) & set(e["query_indices"]))
        other = run_random_protocol(self.labels, self.predictions, self.subjects, repeats=3, bootstrap=20)
        self.assertEqual(report, other[0])
        self.assertEqual(episodes, other[2])
        np.testing.assert_allclose(scores["A/offset/6/0.0"], 0, atol=1e-10)
        np.testing.assert_allclose(scores["E/offset/6/0.0"], 0, atol=1e-10)
        np.testing.assert_allclose(scores["A/offset/6/3.0"][..., 0], 10/3)
        np.testing.assert_allclose(scores["E/offset/6/3.0"][..., 0], 20/3)

    def test_query_reference_changes_do_not_leak_into_fitted_correction(self):
        labels = self.labels[:12].copy()
        subjects = np.repeat("a", 12)
        predictions = {k: p[:, :12].copy() for k, p in self.predictions.items()}
        _, scores, episodes, _ = run_random_protocol(labels, predictions, subjects, repeats=1, bootstrap=10)
        support, query = episodes[0]["support_indices"], episodes[0]["query_indices"]
        labels[query] += [40., 20.]
        _, changed, other_episodes, _ = run_random_protocol(labels, predictions, subjects, repeats=1, bootstrap=10)
        self.assertEqual(episodes, other_episodes)
        np.testing.assert_allclose(scores["A/offset/6/0.0"], 0)
        np.testing.assert_allclose(changed["A/offset/6/0.0"], np.broadcast_to([40., 20.], (3, 1, 1, 2)))

    def test_repeated_seeds_are_not_independent_participants(self):
        report, _, _, _ = run_random_protocol(self.labels, self.predictions, self.subjects, repeats=2, bootstrap=100)
        one = {k: p[:1] for k, p in self.predictions.items()}
        once = run_random_protocol(self.labels, one, self.subjects, repeats=2, bootstrap=100)[0]
        for a, b in zip(report["conditions"], once["conditions"]):
            np.testing.assert_allclose(a["participant_ci95"], b["participant_ci95"])
        with self.assertRaisesRegex(ValueError, "more windows"):
            episode_indices(np.arange(6), 6, np.random.default_rng(1))

    def test_alignment_complete_seeds_and_matching_recipes_are_required(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            audit = {"hash": "synthetic-dataset", "indices": {"validation": np.arange(36)},
                     "labels": self.labels, "subjects": self.subjects}
            directories = {"A": [], "E": []}
            for model in directories:
                for seed in (1, 2, 3):
                    d = root / f"{model}-{seed}"
                    atomic_json(d / "report.json", {"provenance": {"kind": "development", "dataset_hash": audit["hash"],
                                "config": {"architecture": "v1" if model == "A" else "wider_resnet",
                                           "seed": seed, "attention": "none", "loss": "standardized_mse"}}})
                    np.savez(d / "predictions.npz", rows=np.arange(36), labels=self.labels,
                             subjects=self.subjects, predictions=self.predictions[model][seed-1])
                    directories[model].append(d)
            canonical, loaded, records = load_predictions(directories, audit, (1, 2, 3))
            self.assertEqual(len(records), 6)
            self.assertEqual(loaded["A"].shape, (3, 36, 2))
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                load_predictions({"A": directories["A"][:2], "E": directories["E"]}, audit, (1, 2, 3))
            d = directories["E"][0]
            np.savez(d / "predictions.npz", rows=np.arange(36)[::-1], labels=self.labels,
                     subjects=self.subjects, predictions=self.predictions["E"][0])
            with self.assertRaisesRegex(ValueError, "aligned"):
                load_predictions(directories, audit, (1, 2, 3))


if __name__ == "__main__":
    unittest.main()
