# Study dataset

The private dataset is a compressed NumPy archive called **recordings.npz**. It preserves the numerical samples and all seven original metadata fields from each row. This folder contains the converter and [aggregate inventory](aggregate.json).

~~~sh
python data/prepare.py --archive "$RESTRICTED/data.zip" --out "$RESTRICTED/recordings.npz"
~~~

The November 30 inventory and both reports use the six CSV files in this single ZIP. Five files contain 18 ten-second windows and one contains 30. Six consecutive windows share one cuff entry. Additional study visits can be supplied by repeating `--archive`. Stable subject codes join visits, and the evaluation sorts each code's cuff blocks by recording time.

| Array | Shape | Meaning |
| --- | --- | --- |
| `waves_raw` | Float64 [N, 2, 1250] | ECG in converter-input mV, then raw infrared PPG counts. |
| `bp` | Float64 [N, 2] | Entered systolic and diastolic pressure in mmHg, repeated within a cuff block. |
| `subject`, `event_id` | [N] | Internal study code and archive-wide cuff block key. Identical numeric pressures can occur in different events. |
| `start_us` | Int64 [N] | Wall-clock window start in microseconds. Naive times use the device's civil clock. Each window spans ten seconds. |
| `leadoff`, `ir_median` | [N] | Count of ECG lead-off samples and median raw infrared level. |
| `legacy_match`, `legacy_conflict` | Boolean [N] | Historical waveform and timestamp match, and blood pressure disagreement. A dispute flags the whole event. |
| `archive`, `filename`, `layout` | String [N] | Source of each input row and counter interpretation. |
| `original_metadata` | String [N, 7] | Original values in source order, including counter strings and wall timestamp. |
| `schema`, `fs_hz`, `channels`, `legacy_checked` | Metadata | Schema version, nominal rate, channel order and historical-source check status. |

Both workflows accept `--quality screened` (default), `paired`, or `cuff`. In this ZIP, the cuff set contains all 20 blocks. The paired set excludes windows with full ECG lead-off. The screened set also excludes individual windows with a median infrared level below 1,000 counts. This threshold describes the signal gap in this batch. Partial lead-off flags remain recorded. A block contributes if at least one window remains.

The ZIP contains 150,000 samples per channel. All 120 paired waveforms are numerically distinct. Across its 20 cuff blocks, median systolic and diastolic pressures were 120 and 75.5 mmHg. There were 24 windows with zero ECG lead-off samples, 78 with partial lead-off and 18 with complete lead-off.

The [aggregate report](collection-summary.pdf) and [meeting slides](collection-slides.pdf) summarize the public counts and pressure distributions. Their editable LaTeX files sit alongside the PDFs. The detailed team versions include recording-level exhibits and remain in the restricted analysis workspace.
