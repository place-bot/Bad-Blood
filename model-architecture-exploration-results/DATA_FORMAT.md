# Data format

The training code accepts datasets of different sizes through the array format
below. This format describes signal preprocessing, blood-pressure labels and
participant identities consistently across the two model families.

## Population/source training arrays

| File | Shape / type | Contents |
|---|---|---|
| `waves.npy` | `N x 2 x 1250`, float32 | Channel 0 ECG; channel 1 PPG; filtered ten-second windows sampled at 125 Hz, each active channel independently min-max normalized to [0,1] |
| `y.npy` | `N x 2`, numeric | SBP then DBP, in mmHg; no standardization before saving |
| `subjects.npy` | `N`, NumPy fixed-width string | Canonical participant ID for every segment |
| `indices.npy` | `K`, integer, optional | Eligible rows of these arrays, allowing train and validation to reference different participants in the same files |

For PPG-only data, channel 0 contains zeros and is masked by the model. The
dual version expects a nonflat signal in each channel. Both methods predict
scalar SBP/DBP from labels paired with the signal windows. The data preparation
records how each dataset's reference labels were derived and aligned.

The [manifest template](examples/manifest.example.json) describes the file
locations. Each split accepts a **list of shards**, allowing the dataset to span
multiple arrays. Train, validation and test contain different participants,
identified consistently across sessions, shards and overlapping source releases.

Paths are absolute or relative to the manifest file. NumPy `.npy` is used rather
than compressed `.npz` for the population waveforms so it can be memory-mapped.
Only labels, IDs, indices and batches of signals are loaded; raw waveforms remain
on disk. The loader supports numeric arrays and fixed-width string IDs without pickle.

```python
import numpy as np
# w: already filtered and synchronized N x 2 x 1250 segments
span = np.ptp(w, axis=2, keepdims=True)
# Active channels have already passed quality and nonflat-signal checks.
x = (w - w.min(axis=2, keepdims=True)) / span
np.save('waves.npy', x.astype('float32'))
np.save('y.npy', sbp_dbp_mmHg.astype('float32'))
np.save('subjects.npy', canonical_participant_ids.astype('U64'))
```

For PPG-only data, the normalization applies to the PPG channel; a separate
zero-filled ECG channel completes the two-channel array.
Normalization uses each window independently. Label mean/SD and PairSE feature
mean/SD are learned only on source training data. The original study used
PulseDB's filtered `ECG_F`/`PPG_F`, `SegSBP`/`SegDBP` fields. This package does
not add a raw-sensor filter or assume all datasets use those field names.

The loader scans finite values, shapes, nonflat active signals, [0,1] ranges and
SBP > DBP. Source-specific artifact and label-quality processing precedes these
format checks, with exclusion rules recorded during data preparation. A failed
format check produces an error rather than changing the set of training rows.

## One-person personalization input

Each personal `.npz` file represents **one person and one ordered recording clock**:

| Key | Shape | Contents |
|---|---|---|
| `x` | `N x 2 x 1250` | Same normalized signals; PPG fitting also accepts `N x 1 x 1250` |
| `y` | `N x 2` | Known SBP/DBP labels in mmHg |
| `start` | `N` | Window-start seconds, strictly increasing |
| `end` | `N` | Window-end seconds; `end - start = 10` |

The timestamps represent the actual recording timeline, including gaps between
recordings or visits.
The helper `prepare_personal.py` reserves the chronological last 20%, applies
the guard and produces a development-only file. It also checks that the three
internal expanding validation periods can be constructed. Overlapping segments
remain together in time; random splitting is not used.

The selected method assumes enough within-person references for those folds.
Its reference labels are paired BP measurements. The number of independent
labels is determined by the reference measurements, rather than signal duration
or interpolation between cuff readings.

Personal predictions require the same person's stored development reference
bank. Source-dataset retraining can use many participants, while personal fitting
uses one person's records at a time. In an unseen-person evaluation, the personal
test participants are separate from source training and source validation.
