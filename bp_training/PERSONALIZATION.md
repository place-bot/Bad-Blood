**Personal offset enrollment and later-session evaluation**

Implemented October 27, 2026; extended November 3 with residual-head fitting and episodic backbone optimization. This implements the [December plan](../docs/PERSONALIZED_BP_PLAN_DECEMBER_2026.md): a population bundle plus regularized personal adaptation, a separate enrollment/query evaluator, and explicit Pi loading. Automatic public-data chronology recovery, physical sensor capture and personal accuracy measurements remain future work.

The personal model uses no cuff during normal inference. Cuff/reference values are used to fit the offsets during enrollment and to measure agreement on later events. No personal data have been collected or fitted by this implementation; automated checks use synthetic examples.

**Workflow**

The selected A release can now be built, evaluated and packaged with `finalize-candidate`; see [the compact personal-model release guide](../docs/COMPACT_PERSONAL_MODEL.md). It includes the exact base-manifest hash in an enrollment template and keeps the individual adapter unfitted until real enrollment events exist.

1. Export a completed population run with the existing `export` command. Retain its training manifest for participant-exclusion checks.
2. Choose and freeze the adaptation protocol on development people. Its `base_manifest_sha256` is the SHA-256 of the exported population `manifest.json`.
3. Record distinct reference events with waveform provenance, actual timestamps and all unsuccessful attempts. Store them privately as the event format below.
4. Run `enroll-personal` with support only. There is deliberately no query argument.
5. Load the frozen personal artifact on the Pi or score it on later query events. Evaluation never refits offsets.

These commands assume the CRC environment is loaded and actual paths have been configured. Outputs must be outside the public repository and must not already exist. Full training-manifest validation scans the prepared data; run that audit in an appropriate compute allocation.

```bash
python -m bp_training export --run-dir "$BP_RUN" --output "$BP_BASE_BUNDLE"
sha256sum "$BP_BASE_BUNDLE/manifest.json"

python -m bp_training enroll-personal \
  --bundle "$BP_BASE_BUNDLE" --training-manifest "$BP_TRAINING_MANIFEST" \
  --protocol "$BP_PERSONAL_WORK/protocol.json" \
  --support "$BP_PERSONAL_WORK/enrollment.json" \
  --output "$BP_PERSONAL_WORK/personal-six-events"

python -m bp_training evaluate-personal \
  --bundle "$BP_BASE_BUNDLE" --personalization "$BP_PERSONAL_WORK/personal-six-events" \
  --protocol "$BP_PERSONAL_WORK/protocol.json" \
  --support "$BP_PERSONAL_WORK/enrollment.json" --query "$BP_PERSONAL_WORK/later-sessions.json" \
  --output "$BP_PERSONAL_WORK/evaluation-six-events"
```

**Frozen protocol format**

All fields are required; unknown fields are rejected. This example contains a placeholder hash that must be replaced. The shrinkage strength and timing limits are illustrative settings, not values validated for the wearable or a clinical protocol.

```json
{
  "schema": "bp_personal_protocol_v1",
  "scope": "prospective",
  "participant_id": "private-person-token",
  "sensor_config_id": "ecg-ppg-placement-preprocessing-v1",
  "base_manifest_sha256": "REPLACE_WITH_THE_BASE_MANIFEST_SHA256",
  "support_events": 6,
  "shrinkage_events": 3.0,
  "min_query_gap_seconds": 86400,
  "require_new_session": true,
  "max_pairing_delay_seconds": 120,
  "reference_kind": "cuff"
}
```

The fitted correction is `sum(reference - population_prediction) / (N + shrinkage_events)` for each output. Zero shrinkage fits the ordinary mean residual. The proposed six-event pilot does not determine an optimal shrinkage value; that must be chosen on development people. Scope `development` permits population-validation people but excludes population-training people. Scope `prospective` excludes everyone in the population development manifest. `reference_kind` can also be `arterial_window` for explicitly labeled public-data experiments; it does not make those examples equivalent to cuff events.

The protocol's canonical JSON hash is stored in the adapter. A changed protocol requires a new enrollment artifact. Software can bind files to a declared protocol; it cannot prove that an investigator froze the protocol before viewing future results.

**Regularized personal residual head**

An optional `bp_personal_protocol_v2` adds exactly `"method": "ridge"` and a positive `"ridge_lambda"` to the protocol above. All existing identity, timing, exclusion and failed-attempt checks still apply. The compact CNN remains frozen during enrollment. Its 32-dimensional final hidden activation is normalized to unit length, and a regularized linear correction is fitted to enrollment residuals. Centered features separate the slope correction from the shrunk personal offset. The fit solves a six-by-six system for six enrollment events; the saved adapter needs only 64 head weights, 32 feature-center values and two offsets.

Inference computes the population estimate and hidden features in one CNN pass, then applies the saved correction. No cuff measurements, enrollment waveforms or query labels are read during inference. The adapter binds the feature implementation hash as well as the base model and personal-runtime hashes. Existing offset artifacts keep their distinct schema; package the exact runtime matching any artifact. Old portable releases remain self-contained with their original runtime.

The development optimizer compares offset strengths 0/1/3/10 and residual-head ridge strengths 0.01/0.1/1/10 with offset shrinkage 0/3. It warm-starts all three A seeds, trains separate offset-oriented and residual-head-oriented backbones with disjoint six-support/twelve-query episodes, freezes BatchNorm statistics and dropout, and retains an epoch-zero fallback. Population training people supply all weight gradients. One half of development validation people selects checkpoints/settings; the other half checks the locked choice against the tuned simple-offset baseline. Both halves previously influenced original checkpoint selection, so this is still development evidence, not a new independent test. See `python -m bp_training optimize-personal --help` and the CRC `optimize_personal_job.sh` launcher.

The prespecified promotion gate requires at least 5% combined improvement, a paired participant-bootstrap interval entirely below zero, and no target worsening over 5%. A simulated 3-mmHg enrollment-noise analysis is reported separately; it is a sensitivity analysis, not an estimate of the real cuff's noise. No larger personal head is deployed solely because it is available.

**Event data format**

One event corresponds to one distinct reference measurement and one predeclared ten-second waveform, stored as a numeric `.npy` array of shape `(2,1250)` in ECG/PPG order. Use `raw125` for unfiltered samples or `filtered` for signals already prepared under the frozen input contract. Do not filter an already filtered signal twice.

```json
{
  "schema": "bp_personal_events_v1",
  "participant_id": "private-person-token",
  "sensor_config_id": "ecg-ppg-placement-preprocessing-v1",
  "clock_id": "utc_epoch_seconds",
  "input_format": "raw125",
  "reference_kind": "cuff",
  "events": [
    {
      "event_id": "enrollment-visit1-cycle1",
      "reference_id": "cuff-visit1-cycle1",
      "session_id": "enrollment-visit1",
      "recording_id": "continuous-recording-visit1",
      "window_start_s": 1000.0,
      "window_end_s": 1010.0,
      "context_start_s": 1000.0,
      "context_end_s": 1010.0,
      "reference_time_s": 1050.0,
      "reference_mmHg": [120.0, 75.0],
      "waveform": {"path": "waves/visit1-cycle1.npy", "sha256": "REPLACE_WITH_FILE_SHA256"},
      "unavailable_reason": null
    }
  ]
}
```

This is a schema illustration with invented values, not a recording or a usable six-event enrollment set. Use real UTC epoch seconds for new recordings. A source-relative clock must identify one original record; never invent a UTC time or infer order from PulseDB array row indices. Enrollment and query clocks must match. Timestamps are declared evidence, not inferred from waveform files.

`context_start_s` and `context_end_s` cover all samples used in preprocessing, including any preceding filter context. The predictor consumes a completed ten-second window; no samples after its end may enter preprocessing. Contexts must not overlap between reference events. A reference follows the window within the declared pairing limit. The current window-local raw adapter needs no extra context.

Relative waveform paths resolve against the event JSON's directory. File hashes are verified before fitting/scoring. Event IDs and reference IDs must be unique; repeated waveform files are rejected. Actual sensor config IDs should version sensor models, placement, timing and preprocessing. They are checked against the explicitly selected runtime setup, not automatically read from hardware.

Preserve unsuccessful attempts: set `waveform` to null when no usable signal is available, or `reference_mmHg` to null when the reference fails, and provide a nonempty `unavailable_reason`. An available pair must use a null reason. Enrollment requires exactly the declared number of usable pairs but keeps failures in its provenance. Query scoring preserves every attempted event, including abstentions; it does not silently remove failures or treat repeats as replacements.

The current ND segment CSV has relative within-window times and no visit-level clock. Its values can be stored as a waveform array, but the event manifest also needs original recording/session timestamps. The implementation does not fabricate those missing fields. It also does not replace signal-quality screening or the collection procedure.

**Later-session protections and reporting**

Evaluation verifies the base bundle, runtime, person/setup identifiers, protocol and original enrollment hashes. It rejects reused events, references or waveform files. Every query preprocessing interval must start after the last enrollment context/reference plus the declared gap. A new-session protocol rejects shared session or recording IDs as well.

The output `report.json` contains event predictions and reference values, per-session summaries and overall descriptive statistics. Keep it in restricted storage. It reports:

- Population and personal model errors alongside last-enrollment-reference and enrollment-mean baselines.
- `paired_finite_metrics`, which include finite but physically unordered model outputs, preventing offline error from improving through silent output rejection.
- `matched_usable_metrics`, evaluated on the same events where both models return usable BP ordering.
- Constant-reference baseline errors on all valid-reference events, including events without usable waveforms.
- Availability over all attempts and separately over events with valid references, plus unavailable-signal/reference counts.

When no paired predictions exist, errors are null and availability is zero. No participant-bootstrap interval is produced for a one-person evaluation. Recorded reference events remain clustered within sessions. This report establishes neither population performance nor superiority to the labeling cuff.

**Pi integration and artifact boundaries**

```bash
python deployment/raspberry-pi/app.py \
  --bundle "$BP_BASE_BUNDLE" \
  --personalization "$BP_PERSONAL_WORK/personal-six-events" \
  --participant-id private-person-token \
  --sensor-config-id ecg-ppg-placement-preprocessing-v1 \
  --raw-input "$BP_PERSONAL_WORK/recorded-session.csv" \
  --session "$BP_PERSONAL_WORK/recorded-session.json" --threads 1
```

This uses the existing recorded raw replay, not a new physical device driver. The app requires all personal-selection flags together and continues to apply its existing freshness/quality/output gates. Participant identity is operator-declared; ECG/PPG are not used to authenticate a person. The displayed model identifies the personal correction, and the API bundle ID identifies the exact personal release. Omitting personal selection retains the previous population/V1 behavior; a failed personal load never silently falls back.

`adapter.json` contains offsets and provenance hashes, not reference labels or waveforms. Its manifest verifies the adapter file and personal runtime. It binds to the exact population manifest. This separate wrapper preserves the existing population release format and runtime-file hashes. Changes to the personal runtime require rebuilding/checking personal releases; existing population releases are unaffected.

Tests cover known-offset recovery, later-query label independence, participant/cohort exclusion, chronology and filter-context overlap, duplicate references, failed attempts, artifact tampering, output collisions and Pi-loader parity. Run:

```bash
python -m unittest discover -s tests -p 'test_personalization.py' -v
```

**Exploratory comparison with the existing public data**

`python -m bp_training compare-personal-offsets --help` exposes a separate development experiment for saved A/E evaluation predictions. `deployment/crc/compare_personal_job.sh` schedules it on CRC. This command does not create a deployable personal adapter or claim later-session performance.

The prepared PulseDB arrays and original subset metadata do not contain recording/session timestamps. The upstream `VitalDB_Train_Info.mat` index contains subject and segment indices, but these alone do not establish chronological or visit boundaries. Do not invent event timestamps to pass the prospective evaluation checks.

The exploratory protocol uses all three training seeds, 20 reproducible random partitions per person, nested enrollment budgets of 1/3/6 windows, and a common scoring pool excluding all six enrollment candidates. Models and constant-reference baselines share exactly the same windows. Offsets use enrollment labels only. The prespecified primary setting is six labels with three-event shrinkage; zero shrinkage is a sensitivity analysis. The enrollment-mean and randomly ordered last-support-reference baselines test whether waveform predictions add value beyond personal reference values.

Reports average seeds and partitions within each person before bootstrapping participants. Intervals are conditional on these trained models and this development protocol. They are not uncertainty estimates for deployment or independent cuff measurements. Nearby windows can be correlated, arterial-window labels differ from cuff readings, and these validation subjects already influenced checkpoint/architecture selection. Random disjoint windows cannot replace testing on later visits with the intended sensors.

The fresh private output directory retains a protocol and input hashes, aggregate report, explicit episode indices, per-person errors, and completion status. Tests are in `tests/test_personal_compare.py`.
