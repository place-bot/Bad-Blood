# Three final blood pressure models for Raspberry Pi

Each model takes the same 10 seconds of synchronized ECG and PPG (125 Hz, 1,250 samples per channel) and returns systolic and diastolic pressure in mmHg.

| Model | Final weights | Data used for the final fit |
| --- | --- | --- |
| ND-1 batch model | [01 · weights.pt](01_nd1_batch/weights.pt) | Original `general` release, calibrated on 102 first-batch windows from 17 cuff readings. |
| ND-1+2 batch model | [02 · weights.pt](02_nd1_plus2_batch/weights.pt) | Starts from model 1 and uses all 259 retained second-batch windows from 44 cuff readings. |
| ND-1+2+specific person model | [03 · S001 weights.pt](03_nd1_plus2_specific_person_S001/weights.pt) | Starts from model 2 and uses all 17 retained windows from the demo participant, **S001**, with three cuff readings. |

The [training code and 80/20 evaluation](../model%20training/nd-three-models/) document the split-trained comparison and the subsequent full-data refits.

### Running the three models

The complete folder can be copied to a Pi with Python, NumPy, SciPy and CPU PyTorch. Each weight file has a matching manifest and a public PulseDB waveform fixture. The loader verifies all three bundles and the parent weights before predicting.

From this folder, the following command prints estimates for a public example:

```sh
python compare.py --row 1
```

For a live acquisition CSV, the browser display follows the most recent complete window:

```sh
python compare.py --serve --input "/path/to/acquisition.csv"
```

The display is available at `http://127.0.0.1:8765`. For a laptop connected to the Pi by SSH, `ssh -L 8765:127.0.0.1:8765 USER@PI_HOST` makes the same address available in the laptop browser.

The reader accepts the original wide CSV, the second-batch compact CSV and continuous raw `time_s,ecg_raw,ppg_raw` samples. An acquisition script can initialize `ThreeModels()` once and call `predict(window, "raw125")` on an array shaped `(2, 1250)` in ECG, PPG order. The three predictions use waveform values alone.
