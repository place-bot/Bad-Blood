# ND three-model comparison

The three models estimate systolic and diastolic pressure in mmHg from the same ten-second ECG and PPG window. The evaluation uses the original ND-1 release and split-trained copies of the two subsequent fits. The Raspberry Pi uses the final full-data copies. [Three Raspberry Pi bundles](../../final%20three%20model%20parameters/)

## Random 80/20 window test

The participant-stratified split reserved **70 test windows and 277 fitting windows across 20 study codes**. Stage 2 used 207 second-batch fitting windows. Each stage-3 fit used only its participant's fitting windows and started from the stage-2 weights fitted on that split.

| Model | SBP MAE | DBP MAE | SBP RMSE | DBP RMSE |
| --- | ---: | ---: | ---: | ---: |
| ND-1 batch model | 12.63 | 9.07 | 13.68 | 9.45 |
| ND-1+2 batch model | 6.61 | 4.73 | 7.32 | 5.30 |
| ND-1+2+specific person model | **3.69** | **2.75** | **4.01** | **3.17** |

MAE is mean absolute error and RMSE is root mean squared error. Each metric is computed within a person and then averaged equally across the 20 codes. All 70 test windows share their cuff reading with a fitting window. The original ND-1 model had already used the 18 first-batch windows in this test. [Full-precision CSV](results/random-window-80-20.csv) · [One-page report](results/ND_Three_Model_Evaluation_20261210.pdf)

## Training and refitting

1. **Starting model.** ND-1 is the published `general` checkpoint. Its 37,666-parameter residual CNN was pretrained on public waveforms and its output layer was calibrated on 102 first-batch windows from 17 cuff readings. The pipeline loads that exact checkpoint. [Original release and training manifest](https://github.com/place-bot/Bad-Blood/tree/28ae75565dd91de587a625db2e8791021f8e229b/data/collected_data/models/general) · [Upstream training code](https://github.com/place-bot/Bad-Blood/tree/28ae75565dd91de587a625db2e8791021f8e229b/bp_training)
2. **Window selection and features.** The seed is `20261210`. A reproducible permutation within each code selects the test windows. The two inputs are raw first-batch signals with the published bandpass filters and min-max normalization, or compact second-batch signals with per-channel, per-window min-max normalization. Prior filtering of the second batch is unconfirmed. The frozen CNN maps each window to 32 features. [Merged dataset format and preparation](../../data-collected/data/README.md) · [Waveform processing](../../final%20three%20model%20parameters/bp_runtime/preprocessing.py)
3. **ND-1+2 update.** Starting from ND-1, the final linear layer is updated on the second batch. Each cuff reading contributes once through the mean of its available fitting-window features. Ridge regression fits the difference from the parent prediction, with penalty 1 for the coefficients and a free intercept. [Exact ridge update and export](bp_training/collected_finetune.py)
4. **Personal update.** Each code gets a separate copy of the corresponding ND-1+2 model. The same ridge calculation uses that person's previous measurements. The 70-window evaluation is completed before full-data fitting starts. [Split, fitting, evaluation and export](train.py)
5. **Final weights.** The original ND-1 weights are preserved. The ND-1+2 update uses all 259 eligible second-batch windows from 44 cuff readings. Each personal fit then starts from this full-data parent and uses all of its own eligible windows. The demo participant is **S001**, with 17 windows from three cuff readings.

## Reproducing the run

From the repository root, the training script accepts the merged field `recordings.npz` and a new local output directory. Its dependencies are the same NumPy, SciPy and CPU PyTorch used by the deployment bundle. The reference run used Python 3.12.13, NumPy 2.5.3, SciPy 1.18.1 and PyTorch 2.14.0.

```sh
python "model training/nd-three-models/train.py" \
  --data "/path/to/recordings.npz" \
  --out "/path/to/new-run"
```

The run produces the aggregate CSV first, followed by the three deployable bundles, the other full-data personal fits and a `run.json` receipt. Its test-index SHA-256 is `53a280eda56fd17e1d96e859bcc75d86c5f678397c6c06e0e693c7bdbdb55050` for the published data ordering. The report can be regenerated from the aggregate CSV with [make_report.py](make_report.py) and ReportLab.
