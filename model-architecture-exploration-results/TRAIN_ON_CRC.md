# CRC training workflow

The examples below use `model-architecture-exploration-results/` as the working
directory and a CUDA-compatible PyTorch environment within a CRC GPU allocation.
Dependencies are listed in `requirements.txt`; the PyTorch build depends on the
allocated GPU and CUDA environment. Scheduler, account and storage settings
remain specific to the CRC allocation.

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python -m unittest discover -s tests -v
```

Local package verification covered CPU execution. A short run within the CRC
allocation can establish GPU compatibility before a larger campaign.
`--device cuda` reports an error if CUDA is unavailable.

## 1. Dataset preparation

Source data follows [DATA_FORMAT.md](DATA_FORMAT.md). A dataset-specific copy
of `examples/manifest.example.json` records its file locations and
participant-disjoint train, validation and test arrays. Training uses **train
and validation**; test evaluation has a separate entry point.

A matched modality comparison uses the same participants and segments for both
configurations. When ECG is unavailable for some participants, the common-data
subset provides that comparison, with any larger PPG-only cohort reported
separately.

## 2. Population model — shared across participants

```bash
python src/train.py train --stage population --config configs/ppg.json \
  --manifest /YOUR/DATA/manifest.json --seed 42 --device cuda \
  --output /YOUR/RUNS/ppg_seed42

python src/train.py train --stage population --config configs/dual.json \
  --manifest /YOUR/DATA/manifest.json --seed 42 --device cuda \
  --output /YOUR/RUNS/dual_seed42
```

The three-seed comparison uses seeds 42, 43 and 44 for both input modes. Each
run initializes a fresh population model on the prepared dataset.
Outputs include `best.pt`, `last.pt`, `run.json`, `history.json`, `complete.json`.
`best.pt` is an inference checkpoint; `last.pt` also carries optimizer, scheduler,
RNG and completed-epoch state for resuming.

```bash
# Example of resuming the same run with unchanged arguments and settings.
python src/train.py train --stage population --config configs/ppg.json \
  --manifest /YOUR/DATA/manifest.json --seed 42 --device cuda \
  --output /YOUR/RUNS/ppg_seed42 --resume
```

A process interrupted midway through an epoch repeats that epoch. A terminated
first epoch can restart from the recorded configuration even without `last.pt`.
An OS-level writer lock prevents simultaneous writers. Data files, code and
settings are hashed, so resuming a run depends on those inputs remaining
unchanged. Determinism is best effort on CUDA; a CPU resume equality test is
included. Changing settings creates a new run rather than altering a checkpoint.

`bash crc/train_source_models.sh` provides a six-run loop within a GPU
allocation. Its environment variables specify data and output locations. The
script supports population-only training or population training followed by
the pair initializers below.

## 3. Personal model — reusable source initialization

For each input mode and seed, PairSE's reference-conditioned change head starts
from the corresponding population checkpoint. An example:

```bash
python src/train.py train --stage pair --config configs/ppg.json \
  --manifest /YOUR/DATA/manifest.json --seed 42 --device cuda \
  --population /YOUR/RUNS/ppg_seed42/best.pt \
  --output /YOUR/RUNS/ppg_pair_seed42
```

Source training freezes the CNN+SE encoder, caches its features on disk, and
trains the 100→64→32→2 change head using same-person non-self reference pairs.
References are resampled each source-training epoch; a fixed validation pairing
selects the initializer. Feature statistics use source training rows only.
Defaults: Adam, LR 0.001, batch 2,048, MSE on standardized targets, at most 20
epochs, patience 5. Pair construction uses at least two segments per participant.

This **source** pairing learns within-person relations without a chronology
constraint. The **personal** train/validation/test workflow below is chronological
and guarded. The pairing scheme is part of the training configuration reported
alongside new large-dataset results.

## 4. Individual tail adaptation

Each combination of participant, input mode and source seed produces its own
output directory. The personal stage implements the selected tail policy.

```bash
python src/prepare_personal.py --input /YOUR/DATA/person_001.npz \
  --person person_001 --modality ppg --output /YOUR/RUNS/person_001_split

python src/personalize.py --device cuda fit \
  --checkpoint /YOUR/RUNS/ppg_pair_seed42/best.pt \
  --support /YOUR/RUNS/person_001_split/development.npz \
  --output /YOUR/RUNS/person_001_ppg_seed42

python src/personalize.py --device cuda predict \
  --models /YOUR/RUNS/person_001_ppg_seed42 \
  --input /YOUR/RUNS/person_001_split/test_x.npy \
  --output /YOUR/RUNS/person_001_ppg_seed42/test_predictions.npy

python src/score.py --truth /YOUR/RUNS/person_001_split/test_y.npy \
  --predictions /YOUR/RUNS/person_001_ppg_seed42/test_predictions.npy \
  --subjects /YOUR/RUNS/person_001_split/test_subjects.npy \
  --output /YOUR/RUNS/person_001_ppg_seed42/test_metrics.json
```

Each person chooses hyperparameters using only their own development periods;
the selection is separate for SBP and DBP. The held-out final period never enters
`fit`. `--device` and `--threads` precede `fit`/`predict` in this personal CLI.

The personal adapter evaluates **all eligible reference/query pairs**, matching
our selected experiment. Its pair count grows quadratically with the number of
personal windows; one person's frozen feature bank lives on the chosen device.
Participant-wise jobs keep personal fitting separate. Memory use depends on
recording length and pair count; population training instead reads waveform
batches from memory-mapped shards. The existing personal results used the full
calibration bank, so a smaller reference budget represents a separate experiment.

## 5. Evaluation of selected models

For the new population model:

```bash
python src/train.py evaluate --checkpoint /YOUR/RUNS/ppg_seed42/best.pt \
  --manifest /YOUR/DATA/manifest.json --split test --device cuda \
  --output /YOUR/RUNS/ppg_seed42_test
```

For personalized models, `score.py` evaluates the saved test predictions.
A multi-person summary uses concatenated predictions, reference values and
participant IDs. The scorer provides **participant-macro** and segment-pooled
metrics separately: MAE, RMSE, signed Bias, sample error SD, within ±5/10/15 mmHg
proportions, and individual metrics. Three-seed summaries average the metrics
and use sample seed SD (`ddof=1`); each seed remains a separate model run.

The control comparisons share the model's development bank and final test rows:

```text
personal mean:    predict mean(development BP) at every test row
bias correction: population(test signal)
                 + mean(development BP - population(development signal))
```

Personal hyperparameters and model choices use development data only. New large
dataset scores belong in a new dated run; the bundled results are the historical
VitalDB-derived experiment, not results of a CRC run.
