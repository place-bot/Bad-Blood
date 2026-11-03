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
- Select/refit/predict: [personalize.py](../src/personalize.py).
- [Architecture equation and diagram](../ARCHITECTURE.md#personal-pairse-model).

**Update only** the final residual CNN block (`encoder.body.6`), its SE gate
(`encoder.gates.6`), and the pressure-change head (`change`): 33,336 parameters.
Freeze earlier blocks, the original population readout, source normalization,
and BatchNorm running statistics. Dropout is disabled. The last block's
BatchNorm affine parameters remain trainable.

## Each person's own hyperparameter selection

1. Reserve that person's chronological last 20% for testing, with a 10-second
   guard. Use the first 80% for development.
2. Inside that development bank, use three expanding validation periods:
   train 0–50% / validate 50–65%; train 0–65% / validate 65–80%; train 0–80% /
   validate 80–100%. Apply guards at each boundary.
3. Separately for SBP and DBP, choose learning rate `{0.0001, 0.0003}` and
   optimizer updates `{10, 25, 50, 100}`, plus the evaluated zero-update source
   candidate. Minimize equal-fold validation MAE; ties favor fewer updates and
   then the lower learning rate. No other person's validation labels select
   this person's settings.
4. Restart from the common source initializer and refit with the selected
   settings on the person's full development bank. Use Adam, no weight decay,
   gradient clipping at 5, and all valid chronological within-person pairs.
5. Predict the held-out current windows using all development references.
   Take SBP from endpoint 0 and DBP from endpoint 1. Average across references,
   not across the three source seeds.

The fitted output contains `tail_endpoint0.pt`, `tail_endpoint1.pt`,
`selection.json`, and `reference_bank.npz`. Keep that reference bank together
with its person's models; weights alone do not contain the needed reference
signals. A new person receives a fresh copy of the source model.

## Source initialization for a new large dataset

The PairSE source initializer has a trained pressure-change head in addition
to the population encoder. Train the encoder with `--stage population`, then
train the source head with `--stage pair` on the **source train participants**;
select the source checkpoint using disjoint source validation participants.
During this source stage the encoder is frozen. This is preparation for the
personal model family, not another adopted adaptation scope.

`source_reference_weights/` includes the six historical PairSE initializers.
For the new large dataset, use the newly trained matching source initializer
instead. See [the executable workflow](../TRAIN_ON_CRC.md).

Head-only fitting and automatic head/tail selection appear in the archived
comparison tables. They are not the selected method described here.
