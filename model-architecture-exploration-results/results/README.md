# Recorded performance (snapshot 2026-10-15)

All pressure metrics use mmHg. SBP / DBP means systolic / diastolic BP.
These results were measured on the VitalDB-derived PulseDB data; they are not
results from the new large-data CRC training entry point.

## Population CNN + SE

141 test participants, 56,400 windows; mean ± sample SD across three seeds.

| Input | SBP MAE | DBP MAE | SBP / DBP RMSE | SBP / DBP Bias | SBP / DBP error SD |
|---|---:|---:|---:|---:|---:|
| PPG-only | 12.32 ± 0.09 | 7.85 ± 0.22 | 15.73 / 9.88 | -2.05 / -1.64 | 15.57 / 9.67 |
| ECG + PPG | 12.39 ± 0.14 | 8.00 ± 0.05 | 15.89 / 10.19 | -1.76 / -0.89 | 15.78 / 10.15 |

## Personalized tail adaptation

30 people; each person's chronological first 80% for development and last 20%
for testing, with temporal guards. Development: 8,882 windows; test: 2,211.
All controls use the same calibration bank and the same test rows.

Participant-macro metrics: average per person, then across seeds. Error SD
below is the average within-person sample error SD; it differs from pooled
error SD. The ± values in the MAE table are the SD of the three seed scores.

| Input | Method | SBP MAE ± seed SD | DBP MAE ± seed SD |
|---|---|---:|---:|
| PPG-only | Personal mean | 12.24 ± 0.00 | 6.02 ± 0.00 |
| PPG-only | Bias correction | 8.51 ± 0.07 | 5.38 ± 0.06 |
| PPG-only | **Selected tail adaptation** | 6.89 ± 0.36 | 4.29 ± 0.13 |
| ECG + PPG | Personal mean | 12.24 ± 0.00 | 6.02 ± 0.00 |
| ECG + PPG | Bias correction | 9.09 ± 0.27 | 5.70 ± 0.18 |
| ECG + PPG | **Selected tail adaptation** | 7.14 ± 0.11 | 4.31 ± 0.11 |

| Input (selected tail) | RMSE | Signed Bias | Error SD | Within ±5 (%) | Within ±10 (%) | Within ±15 (%) |
|---|---:|---:|---:|---:|---:|---:|
| PPG-only | 8.51 / 5.16 | -0.70 / -0.74 | 6.52 / 3.68 | 47.14 / 65.91 | 75.87 / 92.65 | 90.50 / 98.91 |
| ECG + PPG | 8.86 / 5.22 | -1.57 / -0.77 | 7.18 / 4.00 | 47.01 / 66.76 | 74.28 / 92.23 | 88.56 / 98.42 |

| Input | Seed 42 MAE | Seed 43 MAE | Seed 44 MAE | Reduction vs bias correction (SBP / DBP) |
|---|---:|---:|---:|---:|
| PPG-only | 7.31 / 4.43 | 6.68 / 4.25 | 6.69 / 4.18 | 19.00% / 20.34% |
| ECG + PPG | 7.16 / 4.44 | 7.23 / 4.26 | 7.01 / 4.23 | 21.54% / 24.37% |

Both endpoints beat both controls in the **overall 30-person mean in all three
seeds**. Seed-averaged per-person wins on both pressures against both controls
are 10/30 for PPG and 13/30 for dual. PPG has slightly lower mean error; dual
has lower between-seed variation in this personal comparison.

The personal cohort was examined previously, so this is an exploratory
comparison rather than new external validation. The population and personal
test cohorts differ. Performance numbers do not establish clinical device
certification.

## Evidence

- [Population metrics by seed](pretrained_summary.json).
- [Personal metrics, each person and each seed](personalization_summary.json).
- [Historical full method comparison](personalization_full_comparison.md).
- [Original release verification](original_release_verification.json).
- [Report](../reports/Bad_Blood_V2_Final_Report_20261015.pdf).
