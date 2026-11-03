# Population model: high-resolution residual 1-D CNN + SE

The population model learns **one shared mapping across many participants**.
Its input is the current 10-second signal window, and its outputs are SBP and DBP.

| Version | Information used | Model constructor |
|---|---|---|
| PPG-only | Optical photoplethysmogram (PPG) | `ModalitySE('ppg')` |
| ECG + PPG | Electrocardiogram (ECG) + PPG | `ModalitySE('dual')` |

Both use 38,296 stored parameters and the same residual architecture. The PPG
version masks the ECG channel before encoding. SE means **Squeeze-and-Excitation**:
a learned gate on feature channels, rather than a choice between raw sensors.

- [Architecture with shapes](../ARCHITECTURE.md#population-cnn--se).
- Exact layers: [shared/models.py](../src/shared/models.py), `BPNet` with `se_last`.
- Selected two input versions: [modality_se/model.py](../src/modality_se/model.py).
- Portable training: [train.py](../src/train.py), `--stage population`.
- Prediction: [predict.py](../src/predict.py).

An example of training and prediction from the package directory:

```bash
python src/train.py train --stage population --config configs/ppg.json \
  --manifest /YOUR/DATA/manifest.json --output /YOUR/RUNS/ppg_seed42 \
  --seed 42 --device cuda

python src/predict.py --checkpoint /YOUR/RUNS/ppg_seed42/best.pt \
  --input /YOUR/DATA/current_normalized_windows.npy \
  --output /YOUR/RUNS/predictions.npy --device cuda
```

The ECG + PPG version uses `configs/dual.json` and its own output directory.
The three-seed comparison uses seeds 42, 43 and 44 with the same participant split.

Training uses standardized-target mean squared error, AdamW, learning rate
0.001, weight decay 0.001, batch size 256, input noise SD 0.003, and gradient
clipping at 5. The maximum is 40 epochs; validation stopping patience is 8.
The learning-rate scheduler halves the rate after 3 non-improving epochs.
The best epoch minimizes validation **participant-macro MAE**, averaged over SBP
and DBP. The historical fits ran 9 epochs and retained epoch 1; those epoch
counts are observations, not constraints on the new large dataset.

`reference_weights/` contains the six historical population checkpoints.
Seed 42 is the representative source selected using validation. These weights
provide a reference for the existing results. The training example above
initializes a new model and records a new run. [Full training guide](../TRAIN_ON_CRC.md).
