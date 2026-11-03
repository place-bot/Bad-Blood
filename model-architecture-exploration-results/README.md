# Selected model architectures and exploration results

This folder brings together our two selected model families, their training
code, and the results obtained so far. Both families support **PPG-only** and
**ECG + PPG**. The code supports retraining on a larger dataset through CRC;
the included weights come from our VitalDB-derived PulseDB study.

| Model family | What it learns | Documentation |
|---|---|---|
| **Population model: residual CNN + SE** | One shared mapping from a 10-second signal segment to SBP/DBP, trained across participants | [Population architecture and training](01_population_model/README.md) |
| **Personalized model: PairSE with tail-layer adaptation** | One model per person, using that person's earlier reference signals/BP and current signals; each person selects their own hyperparameters | [Personal architecture and fitting](02_personalized_model/README.md) |

These are separate model families. The personal family initializes its encoder
from a population model, learns a source pressure-change head, and then creates
separate personal copies. A person's final SBP and DBP checkpoints may use
different hyperparameters. **The selected adaptation scope is always the final
CNN block + its SE gate + the pressure-change head.**

## Contents

1. [Data format](DATA_FORMAT.md): array names, shapes, normalization and splits.
2. [CRC training workflow](TRAIN_ON_CRC.md): population training, optional
   pair-source training, then independent personal fitting; CPU/CUDA commands.
3. [Architecture diagrams and tensor shapes](ARCHITECTURE.md).
4. [Results with three-seed standard deviations](results/README.md).
5. [Detailed IEEE report](reports/Bad_Blood_V2_Final_Report_20261015.pdf)
   and [architecture slides](reports/Bad_Blood_V2_Models_Explained.pdf).

```text
01_population_model/       selected population method + six reference checkpoints
02_personalized_model/     selected personal method + six source initializers
src/                      shared exact model definitions + portable train/fit/predict
configs/                  ppg.json and dual.json
examples/                 dataset manifest template
crc/                      shell launch script for an allocated GPU job
results/                  existing measured results and provenance
reports/                  the report and architecture slides
tests/                    CPU workflow, split, resume and adaptation checks
```

## Existing results

MAE in mmHg; mean ± sample SD across seeds 42, 43, 44. SBP = systolic blood
pressure; DBP = diastolic blood pressure. SD here is **between seeds**, not
the spread of individual prediction errors.

| Family / input | SBP MAE | DBP MAE |
|---|---:|---:|
| Population / PPG-only | **12.32 ± 0.09** | **7.85 ± 0.22** |
| Population / ECG + PPG | 12.39 ± 0.14 | 8.00 ± 0.05 |
| Personalized / PPG-only | **6.89 ± 0.36** | **4.29 ± 0.13** |
| Personalized / ECG + PPG | 7.14 ± 0.11 | 4.31 ± 0.11 |

Population: 141 test participants / 56,400 segments. Personalization: 30 people,
each person's first 80% for development and guarded last 20% for testing
(8,882 development and 2,211 test segments). The two panels describe different
cohorts, so their difference is not a matched estimate of improvement. Personalization reduced MAE
relative to matched bias correction by **19.0% / 20.3%** (PPG) and
**21.5% / 24.4%** (dual), for SBP / DBP respectively.

## Version and scope

- Results snapshot: **2026-10-15**. This consolidated code package: **2026-11-03**.
- Historical source commit: `923eaeee9c0068e10697a16f596ece762f32074f`.
- [ORIGIN.json](ORIGIN.json) identifies copied implementations and reference artifacts.
- [PACKAGE_VERIFICATION.json](PACKAGE_VERIFICATION.json) records checks on this package.
- The configurable CRC training entry point supports different dataset sizes and
  locations. The performance numbers above describe the recorded study; new CRC
  runs will produce their own results.
- This folder is self-contained. It does not depend on the larger, separately
  designed architectures in the repository's `bp_training` experiments.
- Raw source waveforms are obtained separately. No ND student records are included.

The IEEE report includes the comparisons behind these choices. The two model
guides describe our selected methods. Full historical personal checkpoints are
available in the
[dated release](https://github.com/place-bot/Bad-Blood/tree/923eaeee9c0068e10697a16f596ece762f32074f/model%20training/v2/final_results_20261015/02_personalization/personal_weights);
personal fitting on a new dataset creates a separate copy for each participant.
