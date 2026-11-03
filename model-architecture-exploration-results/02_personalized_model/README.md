# Personal model: PairSE with tail-layer adaptation

**One participant, one independently fitted model** (two endpoint checkpoints,
one used for systolic BP and one for diastolic BP). Both PPG-only and ECG + PPG
versions are retained.

The inputs are the current waveform window, this same person's earlier
reference waveform windows, and their known scalar SBP/DBP readings. The output
is current SBP/DBP. Continuous arterial blood pressure (ABP) is not an input.

## Selected architecture and fitting scope

- Shared encoder: the [population CNN + SE](../01_population_model/README.md).
- Reference-conditioned model: [PairSE](../src/paired_se/model.py).
- Tail adaptation: [rolling_core.py](../src/rolling_core.py).
- Selection, refitting and prediction: [personalize.py](../src/personalize.py).
- [Architecture equation and diagram](../ARCHITECTURE.md#personal-pairse-model).

Tail adaptation updates the final residual CNN block (`encoder.body.6`), its
SE gate (`encoder.gates.6`), and the pressure-change head (`change`): **33,336
parameters**. Earlier blocks, the population readout, source normalization and
BatchNorm running statistics remain fixed. Dropout is disabled, while the last
block's BatchNorm affine parameters remain trainable.

## Each person's own hyperparameter selection

1. Each person's first 80% of chronologically ordered data forms the development
   bank. The last 20% forms the test set, with a 10-second guard at the boundary.
2. The development bank contains three expanding validation periods: train
   0–50% / validate 50–65%; train 0–65% / validate 65–80%; train 0–80% / validate
   80–100%. Each boundary has a temporal guard.
3. The pipeline selects settings separately for SBP and DBP from learning rates
   `{0.0001, 0.0003}` and update counts `{10, 25, 50, 100}`, alongside the
   zero-update source candidate. Selection minimizes equal-fold validation MAE
   on that person's data. Ties favor fewer updates and then a lower learning rate.
4. Refitting starts from the common source initializer and uses the selected
   settings on the person's full development bank: Adam, no weight decay,
   gradient clipping at 5, and all valid chronological within-person pairs.
5. Test predictions use all development references. SBP comes from endpoint 0
   and DBP from endpoint 1. Predictions are averaged across references; the
   three source seeds are evaluated as separate runs.

The fitted output contains `tail_endpoint0.pt`, `tail_endpoint1.pt`,
`selection.json`, and `reference_bank.npz`. Together, these files contain the
person's selected models and the reference signals used for prediction. Each
new person receives a fresh copy of the source model.

## Source initialization for a new large dataset

The PairSE source initializer has a trained pressure-change head in addition
to the population encoder. The encoder is trained with `--stage population`,
and the source head with `--stage pair`, using the **source train participants**.
A separate group of source validation participants determines the checkpoint.
During this source stage the encoder is frozen. This is preparation for the
personal model family, not another adopted adaptation scope.

`source_reference_weights/` includes the six historical PairSE initializers.
The [CRC workflow](../TRAIN_ON_CRC.md) describes how training on the new dataset
produces a corresponding source initializer for personal fitting.

Head-only fitting and automatic head/tail selection appear in the archived
comparison tables. They are not the selected method described here.
