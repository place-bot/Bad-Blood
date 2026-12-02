**A/E personalization comparison — November 2, 2026**

Completed CRC Grid Engine job **1668729** using existing public development data. The user confirmed there are no new personal sensor/cuff recordings yet. Keep **A (compact V1) plus personal offsets** as the default candidate: E's larger backbone has no clear combined-error advantage after calibration in this experiment.

All errors below are participant-macro mean absolute errors in mmHg, averaged over three model seeds and 20 shared random partitions per person. Combined error weights SBP and DBP equally. There are 194 people, 69,840 source windows, six reserved enrollment candidates and 354 scoring windows per person per partition. The 1/3/6 enrollment sets are nested and the scoring windows are identical across conditions.

| Method | Enrollment labels | SBP MAE | DBP MAE | Combined MAE |
|---|---:|---:|---:|---:|
| A population | 0 | 12.503 | 8.253 | 10.378 |
| E population | 0 | 12.273 | 8.327 | 10.300 |
| A offset, shrinkage 3 | 1 | 11.057 | 7.065 | 9.061 |
| E offset, shrinkage 3 | 1 | 10.865 | 7.130 | 8.998 |
| A offset, shrinkage 3 | 3 | 9.791 | 6.015 | 7.903 |
| E offset, shrinkage 3 | 3 | 9.655 | 6.080 | 7.868 |
| A offset, shrinkage 3 (primary) | 6 | 9.092 | 5.429 | 7.260 |
| E offset, shrinkage 3 (primary) | 6 | 8.981 | 5.496 | 7.238 |
| Enrollment-mean reference | 6 | 11.470 | 6.114 | 8.792 |
| Last randomly ordered enrollment reference | 6 | 14.763 | 7.938 | 11.350 |
| A offset, no shrinkage (sensitivity) | 6 | 8.848 | 5.073 | 6.960 |
| E offset, no shrinkage (sensitivity) | 6 | 8.773 | 5.147 | 6.960 |

The primary setting was recorded before fitting: six labels, with offset `sum(enrollment_reference - enrollment_prediction) / (6 + 3)`. It reduces A's combined error by 30.0%, and E's by 29.7%. Against the six-label enrollment-mean baseline, A improves combined error by 1.532 mmHg (paired participant-bootstrap 95% interval for A minus baseline: −1.793 to −1.275).

E minus A at the primary setting is −0.022 mmHg combined error, with paired participant-bootstrap 95% interval **−0.093 to +0.050**. This does not establish E's superiority or formal equivalence. With no shrinkage, the combined difference is effectively zero (interval −0.071 to +0.072). E's slightly lower SBP error trades against A's lower DBP error.

No shrinkage performs better with six public arterial labels here. That is a sensitivity finding, not a validated choice for noisy cuff enrollment. Keep both strengths visible in development; do not change a prospective individual's protocol after inspecting their later test labels. These results favor spending the next effort on acquisition and later-session validation rather than increasing backbone capacity or unfreezing the whole network.

**What this experiment can and cannot establish**

The prepared arrays lack original recording identity and timing. The upstream subset generator saves subject, signals, labels and demographics, but not recording timestamps. A bounded HDF5 inspection of the 1,850,390,529-byte `VitalDB_Train_Info.mat` source index found `Seg_DBP`, `Seg_SBP`, `Source`, `Subj_Age`, `Subj_BMI`, `Subj_Gender`, `Subj_Height`, `Subj_Name`, `Subj_SegIDX`, and `Subj_Weight`; no timestamp or session fields. Segment indices alone cannot prove temporal or visit separation. Source documentation: [subset generator](https://github.com/pulselabteam/PulseDB/blob/main/Generate_Subsets.m), [metadata preparation guide](https://github.com/pulselabteam/PulseDB/blob/main/Supplementary_Info_Files/File_Preparation_Guide.md).

Consequently, this is **random disjoint-window development evidence**, not later-session testing. Nearby windows may be correlated; source timing is unavailable to audit temporal overlap. Arterial-window labels are not independent cuff measurements. These validation people previously influenced checkpoint and architecture selection, so they are not a fresh final test cohort. Seeds and repeated partitions are averaged within people before bootstrapping 194 people; the intervals are conditional on these models and this protocol. Constant-reference baselines do not depend on model seed; their repeated seed entries do not add evidence.

The results do not demonstrate cuff-level accuracy, performance on the intended sensors, or retention after sensor reattachment. No deployable individual adapter was created from public subjects. Actual later-session testing remains pending collection of cuff-paired ECG/PPG with reference, recording and session timestamps.

**Reproducibility and validation**

- Frozen source: `/users/brabidea/bad-blood-crc/source-3d_qivrh`.
- Inputs: A/E's three aligned evaluation runs under `/users/brabidea/bad-blood-crc/evaluations/campaign-20261027T141536Z`.
- Audited manifest: `/users/brabidea/bad-blood-crc/manifests/vitaldb-development-v1.json`.
- Private results: `/users/brabidea/bad-blood-crc/evaluations/personal-compare-20261103T041441Z` (UTC timestamp; November 2 local time).
- Artifacts: `protocol.json`, `report.json`, `episodes.json`, `person_errors.npz`, and completed `status.json`. Protocol records source/input hashes, settings and limitations. Episode artifacts contain participant identifiers and remain in private storage.
- Entry point: `python -m bp_training compare-personal-offsets --help`; CRC wrapper: `deployment/crc/compare_personal_job.sh`.
- All 15 personalization/comparison tests passed, including query-label isolation, matched/disjoint splits, complete-seed/alignment checks and protection against treating seeds as independent people. Shell syntax and whitespace checks passed. The actual scheduled job completed successfully.
