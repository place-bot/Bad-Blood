"""Synthetic personalization contracts; these tests are not BP accuracy evidence."""

import copy
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

from bp_runtime.personalization import PersonalPredictor
from bp_runtime.preprocessing import from_raw_125, normalize
from bp_runtime.release import BundlePredictor, sha256
from bp_training.config import Config
from bp_training.data import build_manifest
from bp_training.io import ROOT, atomic_json
from bp_training.personal_data import read_events, read_protocol, validate_query
from bp_training.personalization import enroll_personal, evaluate_personal, fit_offset
from bp_training.release import export_run
from bp_training.trainer import train


class PersonalizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.shared = tempfile.TemporaryDirectory()
        root = Path(cls.shared.name)
        data = root / "arrays"
        data.mkdir()
        rng = np.random.default_rng(42)
        np.save(data / "waves.npy", np.stack([normalize(x) for x in rng.normal(size=(12, 2, 1250))]))
        np.save(data / "y.npy", np.column_stack((110 + np.arange(12) * 2, 65 + np.arange(12))).astype("float32"))
        np.save(data / "subjects.npy", np.repeat(["train-a", "train-b", "validation-c"], 4))
        np.save(data / "valid.npy", np.ones(12, dtype=bool))
        np.save(root / "excluded.npy", np.asarray(["historical-heldout"]))
        atomic_json(root / "split.json", {"train": ["train-a", "train-b"], "validation": ["validation-c"]})
        cls.training_manifest = root / "training.json"
        build_manifest(data, cls.training_manifest, root / "split.json", [root / "excluded.npy"],
                       source="synthetic-contract-tests")
        train(Config(device="cpu", threads=1, epochs=1, batch_size=4), cls.training_manifest, root / "run")
        cls.bundle = root / "bundle"
        export_run(root / "run", cls.bundle)

    @classmethod
    def tearDownClass(cls):
        cls.shared.cleanup()

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.protocol = {"schema": "bp_personal_protocol_v1", "scope": "prospective",
                         "participant_id": "new-person", "sensor_config_id": "bench-v1",
                         "base_manifest_sha256": sha256(self.bundle / "manifest.json"),
                         "support_events": 3, "shrinkage_events": 3., "min_query_gap_seconds": 60.,
                         "require_new_session": True, "max_pairing_delay_seconds": 120.,
                         "reference_kind": "cuff"}
        self.protocol_path = self.root / "protocol.json"
        atomic_json(self.protocol_path, self.protocol)
        self.support = self.make_events(3, 1000, "enrollment", 1)
        self.query = self.make_events(3, 90000, "later", 50)
        self.support_path, self.query_path = self.root / "support.json", self.root / "query.json"
        atomic_json(self.support_path, self.support)
        atomic_json(self.query_path, self.query)
        self.personal = self.root / "personal"

    def tearDown(self):
        self.temp.cleanup()

    def make_events(self, n, start, session, seed):
        rng = np.random.default_rng(seed)
        base = BundlePredictor(self.bundle)
        result = {"schema": "bp_personal_events_v1", "participant_id": "new-person",
                  "sensor_config_id": "bench-v1", "clock_id": "synthetic-clock",
                  "input_format": "filtered", "reference_kind": "cuff", "events": []}
        for i in range(n):
            x = normalize(rng.normal(size=(2, 1250)))
            path = self.root / f"{session}-{i}.npy"
            np.save(path, x)
            ref = base.predict(x[None])[0].astype(float) + [10., -5.]
            when = start + i * 180
            result["events"].append({"event_id": f"{session}-{i}", "reference_id": f"cuff-{session}-{i}",
                                     "session_id": session, "recording_id": session + "-record",
                                     "window_start_s": when, "window_end_s": when + 10,
                                     "context_start_s": when, "context_end_s": when + 10,
                                     "reference_time_s": when + 40, "reference_mmHg": ref.tolist(),
                                     "waveform": {"path": path.name, "sha256": sha256(path)},
                                     "unavailable_reason": None})
        return result

    def enroll(self):
        return enroll_personal(self.bundle, self.training_manifest, self.protocol_path, self.support_path,
                               self.personal)

    def evaluate(self, name="evaluation"):
        return evaluate_personal(self.bundle, self.personal, self.protocol_path, self.support_path,
                                 self.query_path, self.root / name)

    def test_shrinkage_has_declared_closed_form(self):
        y = np.asarray([[130., 75.], [150., 90.]])
        p = np.asarray([[120., 80.], [140., 95.]])
        np.testing.assert_allclose(fit_offset(y, p, 0), [10., -5.])
        np.testing.assert_allclose(fit_offset(y, p, 2), [5., -2.5])
        for value in (-1, float("nan"), True):
            with self.assertRaises(ValueError):
                fit_offset(y, p, value)
        with self.assertRaises(ValueError):
            fit_offset([], [], 0)

    def test_residual_head_enrollment_runtime_and_later_query_independence(self):
        from bp_runtime.adaptation import predict_features, fit_residual_head, apply_residual_head
        self.protocol.update(schema="bp_personal_protocol_v2", method="ridge", ridge_lambda=.1)
        atomic_json(self.protocol_path, self.protocol)
        self.enroll()
        saved = (self.personal / "adapter.json").read_bytes()
        adapter = json.loads(saved)
        self.assertEqual(adapter["schema"], "bp_personal_ridge_v1")
        base = BundlePredictor(self.bundle)
        waves = np.stack([np.load(self.root / e["waveform"]["path"]) for e in self.support["events"]])
        p, z = predict_features(base, waves)
        y = np.array([e["reference_mmHg"] for e in self.support["events"]])
        head = fit_residual_head(z, y, p, .1, 3.)
        personal = PersonalPredictor(self.bundle, self.personal, "new-person", "bench-v1")
        np.testing.assert_allclose(personal.predict(waves), apply_residual_head(z, p, head), atol=.01)
        first = self.evaluate("ridge-eval")
        for event in self.query["events"]:
            event["reference_mmHg"][0] += 20
        atomic_json(self.query_path, self.query)
        self.evaluate("ridge-changed-labels")
        self.assertEqual(saved, (self.personal / "adapter.json").read_bytes())
        self.assertEqual(first["scope"], "prospective")
        manifest = json.loads((self.personal / "manifest.json").read_text())
        adapter["feature_runtime_sha256"] = "0"*64
        atomic_json(self.personal / "adapter.json", adapter)
        manifest["sha256"]["adapter.json"] = sha256(self.personal / "adapter.json")
        atomic_json(self.personal / "manifest.json", manifest)
        with self.assertRaisesRegex(ValueError, "feature runtime"):
            PersonalPredictor(self.bundle, self.personal, "new-person", "bench-v1")

    def test_selected_head_portable_release_binds_protocol_and_excludes_private_predictions(self):
        import tarfile
        from bp_training.evaluate import evaluate_run
        from bp_training.finalize import finalize_candidate
        run = self.bundle.parent / "run"
        reference = self.root / "reference"
        evaluate_run(run, reference)
        selection = {"scope": "development_random_windows_only", "selected_runs": [str(run)],
                     "selected_setting": {"method": "ridge", "shrinkage_events": 0., "ridge_lambda": .1},
                     "promoted": True, "selected_arm": "ridge", "relative_combined_improvement": .1,
                     "check_baseline_mae": [10., 6.], "check_candidate_mae": [9., 5.4],
                     "check_paired_difference_ci95": [-1., -.1], "check_people": 1}
        path = self.root / "selection.json"
        atomic_json(path, selection)
        out = self.root / "portable"
        finalize_candidate(run, reference, out, path)
        protocol = json.loads((out / "device/protocol.template.json").read_text())
        self.assertEqual(protocol["schema"], "bp_personal_protocol_v2")
        self.assertEqual(protocol["ridge_lambda"], .1)
        self.assertEqual(protocol["shrinkage_events"], 0.)
        self.assertEqual(protocol["base_manifest_sha256"], sha256(out / "device/model/manifest.json"))
        self.assertIsNone(protocol["participant_id"])
        with tarfile.open(out / "compact-a-personal-ready.tar.gz") as archive:
            names = archive.getnames()
        self.assertTrue(any(n.endswith("bp_runtime/adaptation.py") for n in names))
        self.assertFalse(any(n.endswith("predictions.npz") or "/evaluation/" in n for n in names))

    def test_enroll_evaluate_and_pi_loader_parity(self):
        result = self.enroll()
        self.assertEqual(result["support_events"], 3)
        self.assertEqual(result["max_abs_difference_mmHg"], 0)
        p = PersonalPredictor(self.bundle, self.personal, "new-person", "bench-v1")
        np.testing.assert_allclose(p.offset, [5., -2.5])
        report = self.evaluate()
        m = report["overall"]["paired_finite_metrics"]
        np.testing.assert_allclose(m["population"]["mae"], [10., 5.])
        np.testing.assert_allclose(m["personal"]["mae"], [5., 2.5])
        self.assertEqual(report["overall"]["attempted_events"], 3)
        self.assertEqual(report["overall"]["reading_availability_all_attempts"]["personal"], 1.)
        self.assertNotIn("macro_mae_ci95", m["personal"])
        self.assertNotIn("coverage_of_eligible_rows", m["personal"])
        sys.path.insert(0, str(ROOT / "deployment/raspberry-pi"))
        from app import load_predictor
        loaded, _, identity, label = load_predictor(self.bundle, 1, self.personal, "new-person", "bench-v1")
        x = np.load(self.root / "later-0.npy")[None]
        np.testing.assert_array_equal(loaded.predict(x), p.predict(x))
        np.testing.assert_allclose(p.predict(x, input_format="raw125"),
                                   p.predict(np.stack([from_raw_125(w) for w in x])), atol=.01, rtol=0)
        self.assertEqual(identity, p.bundle_id)
        self.assertIn("personal offset", label)
        with self.assertRaisesRegex(ValueError, "explicit"):
            load_predictor(self.bundle, 1, self.personal)
        # Adapter packaging contains no reference labels or enrollment records.
        self.assertNotIn("reference_mmHg", (self.personal / "adapter.json").read_text())

    def test_query_labels_cannot_change_adapter_or_predictions(self):
        self.enroll()
        before = sha256(self.personal / "adapter.json")
        first = self.evaluate("first")
        for e in self.query["events"]:
            e["reference_mmHg"] = [200., 110.]
        atomic_json(self.query_path, self.query)
        second = self.evaluate("second")
        self.assertEqual(before, sha256(self.personal / "adapter.json"))
        self.assertEqual([e["predictions_mmHg"] for e in first["events"]],
                         [e["predictions_mmHg"] for e in second["events"]])
        self.assertNotEqual(first["overall"]["paired_finite_metrics"], second["overall"]["paired_finite_metrics"])

    def test_future_query_gate_includes_reference_time_and_filter_context(self):
        support = read_events(self.support_path, self.protocol)
        for mutation, message in (("clock", "clocks"), ("reference", "reuse"), ("wave", "reuse"),
                                  ("session", "new sessions"), ("record", "new sessions"),
                                  ("context", "after enrollment")):
            q = copy.deepcopy(self.query)
            e = q["events"][0]
            if mutation == "clock": q["clock_id"] = "different-clock"
            if mutation == "reference": e["reference_id"] = self.support["events"][0]["reference_id"]
            if mutation == "wave": e["waveform"] = self.support["events"][0]["waveform"]
            if mutation == "session":
                for row in q["events"]: row["session_id"] = "enrollment"
            if mutation == "record":
                for row in q["events"]: row["recording_id"] = "enrollment-record"
            if mutation == "context": e["context_start_s"] = 1400
            atomic_json(self.query_path, q)
            with self.subTest(mutation=mutation), self.assertRaisesRegex(ValueError, message):
                validate_query(support, read_events(self.query_path, self.protocol), self.protocol)

    def test_duplicate_reference_windows_bad_timing_and_hashes_fail(self):
        for mutation in ("reference", "wave", "overlap", "pairing", "hash", "bool_time", "future_context"):
            s = copy.deepcopy(self.support)
            if mutation == "reference": s["events"][1]["reference_id"] = s["events"][0]["reference_id"]
            if mutation == "wave": s["events"][1]["waveform"] = s["events"][0]["waveform"]
            if mutation == "overlap": s["events"][1]["context_start_s"] = 1005
            if mutation == "pairing": s["events"][0]["reference_time_s"] = 5000
            if mutation == "hash": s["events"][0]["waveform"]["sha256"] = "0" * 64
            if mutation == "bool_time": s["events"][0]["context_start_s"] = True
            if mutation == "future_context": s["events"][0]["context_end_s"] += 1
            atomic_json(self.support_path, s)
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                self.enroll()
            self.assertFalse(self.personal.exists())

    def test_identity_model_runtime_and_data_binding_fail_closed(self):
        self.enroll()
        for participant, sensor in (("wrong-person", "bench-v1"), ("new-person", "wrong-sensor")):
            with self.assertRaisesRegex(ValueError, "mismatch"):
                PersonalPredictor(self.bundle, self.personal, participant, sensor)
        other = self.root / "other-bundle"
        shutil.copytree(self.bundle, other)
        manifest = json.loads((other / "manifest.json").read_text())
        manifest["bundle_id"] = "changed-base-identity"
        atomic_json(other / "manifest.json", manifest)
        with self.assertRaisesRegex(ValueError, "base bundle"):
            PersonalPredictor(other, self.personal, "new-person", "bench-v1")
        self.support["events"][0]["reference_mmHg"][0] += 1
        atomic_json(self.support_path, self.support)
        with self.assertRaisesRegex(ValueError, "Support changed"):
            self.evaluate()
        self.protocol["shrinkage_events"] = 0
        atomic_json(self.protocol_path, self.protocol)
        with self.assertRaisesRegex(ValueError, "Protocol changed"):
            self.evaluate()
        with (self.personal / "adapter.json").open("a") as stream:
            stream.write(" ")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            PersonalPredictor(self.bundle, self.personal, "new-person", "bench-v1")

    def test_population_participant_exclusion_and_support_budget(self):
        for person, scope in (("train-a", "development"), ("validation-c", "prospective"),
                              ("historical-heldout", "prospective")):
            p = {**self.protocol, "participant_id": person, "scope": scope}
            atomic_json(self.protocol_path, p)
            with self.assertRaisesRegex(ValueError, "overlaps"):
                self.enroll()
        atomic_json(self.protocol_path, {**self.protocol, "support_events": 6})
        with self.assertRaisesRegex(ValueError, "exactly"):
            self.enroll()
        self.assertFalse(self.personal.exists())

    def test_invalid_predictions_are_scored_and_have_zero_usable_coverage(self):
        self.enroll()
        with mock.patch("bp_training.personalization._predict", side_effect=[
                np.tile([120., 80.], (3, 1)), np.tile([70., 80.], (3, 1))]):
            result = self.evaluate()["overall"]
        self.assertEqual(result["paired_finite_events"], 3)
        self.assertEqual(result["paired_usable_events"], 0)
        self.assertIsNotNone(result["paired_finite_metrics"]["personal"])
        self.assertIsNone(result["matched_usable_metrics"]["personal"])
        self.assertEqual(result["reading_availability_all_attempts"]["personal"], 0.)

    def test_cli_runs_enrollment_and_later_evaluation(self):
        from bp_training.cli import main
        shared = ["--bundle", str(self.bundle), "--protocol", str(self.protocol_path),
                  "--support", str(self.support_path)]
        with mock.patch.object(sys, "argv", ["bp-train", "enroll-personal", *shared,
                "--training-manifest", str(self.training_manifest), "--output", str(self.personal)]), \
                mock.patch("sys.stdout", new_callable=io.StringIO) as stream:
            main()
            self.assertEqual(json.loads(stream.getvalue())["support_events"], 3)
        with mock.patch.object(sys, "argv", ["bp-train", "evaluate-personal", *shared,
                "--personalization", str(self.personal), "--query", str(self.query_path),
                "--output", str(self.root / "cli-report")]), \
                mock.patch("sys.stdout", new_callable=io.StringIO) as stream:
            main()
            self.assertEqual(json.loads(stream.getvalue())["overall"]["paired_finite_events"], 3)

    def test_unavailable_events_stay_in_denominators_and_zero_predictions_are_supported(self):
        self.enroll()
        self.query["events"][0]["waveform"] = None
        self.query["events"][0]["unavailable_reason"] = "sensor contact lost"
        self.query["events"][1]["reference_mmHg"] = None
        self.query["events"][1]["unavailable_reason"] = "cuff failed"
        atomic_json(self.query_path, self.query)
        report = self.evaluate()
        overall = report["overall"]
        self.assertEqual(overall["attempted_events"], 3)
        self.assertEqual(overall["paired_finite_events"], 1)
        self.assertEqual(overall["valid_reference_events"], 2)
        self.assertAlmostEqual(overall["reading_availability_all_attempts"]["personal"], 2/3)
        self.assertEqual(overall["reading_availability_with_reference"]["personal"], .5)
        self.assertEqual(overall["reference_only_baselines"]["enrollment_reference_mean"]["records"], 2)
        for e in self.query["events"]:
            e["waveform"] = None
            e["unavailable_reason"] = "sensor unavailable"
        atomic_json(self.query_path, self.query)
        empty = self.evaluate("empty")["overall"]
        self.assertIsNone(empty["paired_finite_metrics"]["personal"])
        self.assertEqual(empty["reading_availability_all_attempts"]["personal"], 0)

    def test_protocol_typos_invalid_values_and_existing_outputs_are_rejected(self):
        for field, value in (("support_events", True), ("shrinkage_events", -1),
                             ("min_query_gap_seconds", -1), ("require_new_session", 1),
                             ("base_manifest_sha256", "placeholder")):
            atomic_json(self.protocol_path, {**self.protocol, field: value})
            with self.subTest(field=field), self.assertRaises(ValueError):
                read_protocol(self.protocol_path)
        atomic_json(self.protocol_path, self.protocol)
        self.enroll()
        before = sha256(self.personal / "adapter.json")
        with self.assertRaises(FileExistsError): self.enroll()
        self.evaluate()
        with self.assertRaises(FileExistsError): self.evaluate()
        self.assertEqual(sha256(self.personal / "adapter.json"), before)


if __name__ == "__main__":
    unittest.main()
