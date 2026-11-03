# Run the selected methods on CRC

Run all commands from `model-architecture-exploration-results/`.
Use your CRC allocation and a CUDA-compatible PyTorch environment. The scripts
do not assume a scheduler partition, GPU model, account name or storage path.
Install NumPy/PyTorch from `requirements.txt` as appropriate for that environment;
do not replace the allocated system's CUDA build with a Mac environment.

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python -m unittest discover -s tests -v
```

The local package verification uses CPU. Run a bounded real GPU job on CRC
before submitting a full campaign. GPU availability is checked explicitly;
`--device cuda` does not silently fall back to CPU.

## 1. Prepare the larger dataset

Convert source data according to [DATA_FORMAT.md](DATA_FORMAT.md) and copy/edit
`examples/manifest.example.json` outside the checkout. The manifest specifies
participant-disjoint train, validation and test arrays/shards. The trainer uses
only **train and validation**; test evaluation is a separate command.

Both configurations should use the same participant assignments and segments
for a matched modality comparison. If some participants lack ECG, create an
explicitly documented common-data comparison rather than silently evaluating
the two models on different people.

## 2. Population model — shared across participants

```bash
python src/train.py train --stage population --config configs/ppg.json \
  --manifest /YOUR/DATA/manifest.json --seed 42 --device cuda \
  --output /YOUR/RUNS/ppg_seed42

python src/train.py train --stage population --config configs/dual.json \
  --manifest /YOUR/DATA/manifest.json --seed 42 --device cuda \
  --output /YOUR/RUNS/dual_seed42
```

Repeat seeds 43 and 44 for both input modes. This starts a fresh population
model on your dataset; it does not load the included historical weights.
Outputs include `best.pt`, `last.pt`, `run.json`, `history.json`, `complete.json`.
`best.pt` is an inference checkpoint; `last.pt` also carries optimizer, scheduler,
RNG and completed-epoch state for resuming.

```bash
# Same arguments and settings; append --resume after a stopped run.
python src/train.py train --stage population --config configs/ppg.json \
  --manifest /YOUR/DATA/manifest.json --seed 42 --device cuda \
  --output /YOUR/RUNS/ppg_seed42 --resume
```

A process interrupted midway through an epoch repeats that epoch. A terminated
first epoch can restart from the recorded configuration even without `last.pt`.
An OS-level writer lock prevents simultaneous writers. Data files, code and
settings are hashed; resume rejects changes. Keep datasets read-only while jobs
are running. Determinism is best effort on CUDA; a CPU resume equality test is
included. Changing settings creates a new run rather than altering a checkpoint.

For a convenient six-run loop, run `bash crc/train_source_models.sh` inside an
allocation after setting its documented environment variables. It can train just
the population models, or also the pair initializers below.

## 3. Personal model — prepare the reusable source initializer

For each input mode/seed, train PairSE's reference-conditioned change head from
the corresponding newly trained population checkpoint:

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
epochs, patience 5. Every included person needs at least two segments.

This **source** pairing learns within-person relations without a chronology
constraint. The **personal** train/validation/test workflow below is chronological
and guarded. New large-dataset results must document any source-pairing changes.

## 4. Fit each person's own tail model

Repeat for each new person, input mode and source seed, always using a fresh
output directory. The personal stage exposes only the selected tail policy.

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
Use participant-wise jobs and measure memory for long recordings. The population
trainer scales via memory-mapped shards; this does not make exact all-pair personal
fitting unbounded. Do not silently subsample the personal calibration budget when
claiming reproduction of the existing method.

## 5. Evaluate once the model is selected

For the new population model:

```bash
python src/train.py evaluate --checkpoint /YOUR/RUNS/ppg_seed42/best.pt \
  --manifest /YOUR/DATA/manifest.json --split test --device cuda \
  --output /YOUR/RUNS/ppg_seed42_test
```

For personalized models, use the saved test predictions and the `score.py`
command above. For a multi-person summary, concatenate predictions/truth and
participant IDs, then score them together. Report **participant-macro** and
segment-pooled metrics separately. The scorer writes MAE, RMSE, signed Bias,
sample error SD, within ±5/10/15 mmHg proportions, and individual metrics.
Average metrics across three seeds and compute sample seed SD (`ddof=1`);
do not silently ensemble predictions.

Use the exact same development bank and final test rows for the controls:

```text
personal mean:    predict mean(development BP) at every test row
bias correction: population(test signal)
                 + mean(development BP - population(development signal))
```

Personal hyperparameters and model choices use development data only. New large
dataset scores belong in a new dated run; the bundled results are the historical
VitalDB-derived experiment, not results of a CRC run.
