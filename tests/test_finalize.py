"""Artifact parity must not hide reordered records or inference drift."""

from pathlib import Path
import tempfile
import unittest

import numpy as np

from bp_training.finalize import verify_evaluation_parity


class FinalizeTests(unittest.TestCase):
    def test_export_parity_and_mismatch_rejection(self):
        with tempfile.TemporaryDirectory() as td:
            a, b = Path(td) / "a", Path(td) / "b"
            a.mkdir()
            b.mkdir()
            record = dict(rows=np.arange(3), subjects=np.array(["a", "b", "c"]),
                          labels=np.array([[120., 70.]] * 3), predictions=np.array([[119., 71.]] * 3))
            np.savez(a / "predictions.npz", **record)
            np.savez(b / "predictions.npz", **record)
            self.assertEqual(verify_evaluation_parity(a, b)["max_abs_difference_mmHg"], 0.)
            for key, value in (("rows", record["rows"][::-1]), ("labels", record["labels"] + 1),
                               ("subjects", record["subjects"][::-1]),
                               ("predictions", record["predictions"] + .02),
                               ("predictions", record["predictions"] * np.nan)):
                np.savez(b / "predictions.npz", **{**record, key: value})
                with self.assertRaises(ValueError):
                    verify_evaluation_parity(a, b)


if __name__ == "__main__":
    unittest.main()
