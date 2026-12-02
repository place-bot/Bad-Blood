"""Complete-campaign history eligibility and provenance checks without inference."""

import json
from pathlib import Path
import tempfile
import unittest

from bp_training.campaign import summarize_histories
from bp_training.io import atomic_json, object_hash


class CampaignTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.runs = []
        for seed in (1, 2, 3):
            d = self.root / str(seed)
            config = {"architecture": "v1", "seed": seed}
            dataset = {"synthetic": True}
            code_files = {"synthetic.py": "abc"}
            compat = {"config": config, "dataset_hash": object_hash(dataset),
                      "source_hash": object_hash(code_files), "environment": {"device": "cpu"}}
            atomic_json(d / "provenance.json", {**compat, "code": {"files": code_files}})
            atomic_json(d / "config.json", config)
            atomic_json(d / "dataset.json", dataset)
            atomic_json(d / "status.json", {"state": "completed", "epoch": 2, "best_epoch": 1,
                                             "fingerprint": object_hash(compat)})
            atomic_json(d / "history.json", [
                {"epoch": 1, "seconds": 1., "clipped_fraction": 0.,
                 "validation": {"macro_mae": [10.+seed, 5.+seed], "primary": 7.5+seed}},
                {"epoch": 2, "seconds": 1., "clipped_fraction": 0.,
                 "validation": {"macro_mae": [20., 10.], "primary": 15.}}])
            self.runs.append(d)

    def tearDown(self):
        self.temp.cleanup()

    def test_full_seed_summary_and_no_overwrite(self):
        output = self.root / "summary.json"
        result = summarize_histories(self.runs, output, (1, 2, 3))
        self.assertEqual(result["conditions"][0]["mean_macro_mae"], [12., 7.])
        self.assertEqual(result["conditions"][0]["primary_seed_sd"], 1.)
        self.assertIn("not independent", result["scope"])
        with self.assertRaises(FileExistsError): summarize_histories(self.runs, output, (1, 2, 3))

    def test_incomplete_duplicate_or_running_runs_are_rejected(self):
        for dirs in (self.runs[:2], self.runs + self.runs[:1]):
            with self.assertRaises(ValueError): summarize_histories(dirs, self.root / "bad", (1, 2, 3))
        atomic_json(self.runs[0] / "status.json", {"state": "running"})
        with self.assertRaisesRegex(ValueError, "completed"):
            summarize_histories(self.runs, self.root / "bad", (1, 2, 3))

    def test_altered_provenance_and_selected_epoch_are_rejected(self):
        p = self.runs[0] / "provenance.json"
        old = json.loads(p.read_text())
        new = {**old, "source_hash": "tampered"}
        atomic_json(p, new)
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            summarize_histories(self.runs, self.root / "bad", (1, 2, 3))
        atomic_json(p, old)
        status_path = self.runs[0] / "status.json"
        status = json.loads(status_path.read_text())
        atomic_json(status_path, {**status, "best_epoch": 2})
        with self.assertRaisesRegex(ValueError, "Selected epoch"):
            summarize_histories(self.runs, self.root / "bad", (1, 2, 3))


if __name__ == "__main__":
    unittest.main()
