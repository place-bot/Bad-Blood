# Data contract for a new dataset

The network can be trained on a larger dataset after converting it to this
contract. Dataset size and participant counts are not hard-coded. A directory
name or dataset label alone does not establish equivalent signal preprocessing.

## Population/source training arrays

| File | Shape / type | Contents |
|---|---|---|
| `waves.npy` | `N x 2 x 1250`, float32 | Channel 0 ECG; channel 1 PPG; filtered ten-second windows sampled at 125 Hz, each active channel independently min-max normalized to [0,1] |
| `y.npy` | `N x 2`, numeric | SBP then DBP, in mmHg; no standardization before saving |
| `subjects.npy` | `N`, NumPy fixed-width string | Canonical participant ID for every segment |
| `indices.npy` | `K`, integer, optional | Eligible rows of these arrays, allowing train and validation to reference different participants in the same files |

For a PPG-only source with no ECG, put zeros in channel 0. The PPG configuration
masks it. Dual training rejects flat channels. Both methods predict scalar
SBP/DBP, so ABP waveforms are not required by these interfaces. Reference label
generation and alignment must be defined for the new dataset.

Use the [manifest template](examples/manifest.example.json). Each split accepts
a **list of shards**, so the full dataset need not fit in one array. Use distinct
canonical participant IDs across train, validation and test. IDs must remain
consistent across sessions, shards and overlapping source releases: adding a
new source prefix to the same person does not make them independent.

Paths are absolute or relative to the manifest file. NumPy `.npy` is used rather
than compressed `.npz` for the population waveforms so it can be memory-mapped.
Only labels, IDs, indices and batches of signals are loaded; raw waveforms remain
on disk. Do not supply object arrays requiring pickle.

```python
import numpy as np
# w: already filtered and synchronized N x 2 x 1250 segments
span = np.ptp(w, axis=2, keepdims=True)
# Identify unusable/flat active channels before this transformation.
x = (w - w.min(axis=2, keepdims=True)) / span
np.save('waves.npy', x.astype('float32'))
np.save('y.npy', sbp_dbp_mmHg.astype('float32'))
np.save('subjects.npy', canonical_participant_ids.astype('U64'))
```

For PPG-only, apply that transformation to the PPG channel and separately add
the zero ECG channel; do not divide a zero ECG channel by its zero range.
Normalization uses each window independently. Label mean/SD and PairSE feature
mean/SD are learned only on source training data. The original study used
PulseDB's filtered `ECG_F`/`PPG_F`, `SegSBP`/`SegDBP` fields. This package does
not add a raw-sensor filter or assume all datasets use those field names.

The loader scans finite values, shapes, nonflat active signals, [0,1] ranges and
SBP > DBP. These checks do not substitute for the source-specific artifact and
label-quality preprocessing. Invalid rows must be excluded by a documented
rule before training; the trainer does not silently drop inconvenient examples.

## One-person personalization input

Save an `.npz` for **one person and one ordered recording clock**:

| Key | Shape | Contents |
|---|---|---|
| `x` | `N x 2 x 1250` | Same normalized signals; PPG fitting also accepts `N x 1 x 1250` |
| `y` | `N x 2` | Known SBP/DBP labels in mmHg |
| `start` | `N` | Window-start seconds, strictly increasing |
| `end` | `N` | Window-end seconds; `end - start = 10` |

Do not invent continuity across recordings or reset timestamps between visits.
The helper `prepare_personal.py` reserves the chronological last 20%, applies
the guard and produces a development-only file. It also checks that the three
internal expanding validation periods can be constructed. Overlapping segments
remain together in time; random splitting is not used.

The selected method assumes enough within-person references for those folds.
These reference labels must be actual paired reference BP values, not many
copies/interpolations of one cuff reading. Longer signals without additional
reference measurements do not increase the number of independent BP labels.

Personal predictions require the same person's stored development reference
bank. Source-dataset retraining can use many participants, while personal fitting
uses one person's records at a time. For evaluation on unseen people, exclude
those people from both source training and source validation.
