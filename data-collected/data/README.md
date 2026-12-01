# Study dataset

The private dataset is a compressed NumPy archive called **recordings.npz**. It preserves the numerical samples and all seven original metadata fields from each row. This folder contains the converter and [aggregate inventory](aggregate.json).

~~~sh
python data/prepare.py --archive "$RESTRICTED/data.zip" --legacy "$RESTRICTED/TEST.csv" --out "$RESTRICTED/recordings.npz"
~~~

Additional visits can be supplied by repeating `--archive`. Stable subject codes join visits. Evaluation sorts each person's events by the recorded clock. The historical CSV is optional for unrelated collections. For the November archive it identifies the disputed cuff labels. A prepared NPZ already carries the flags.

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

Both workflows accept `--quality screened` (default), `paired`, or `cuff`. The cuff set removes events with disputed labels. Paired additionally removes windows with full ECG lead-off. Screened additionally removes individual windows with a median infrared level below 1,000 counts. This threshold describes the signal gap in the November hardware batch. Partial lead-off flags remain recorded. A block contributes if it has at least one retained window.

The November archive held 150,000 samples per channel. Its 17 cuff blocks without a known source disagreement had median pressure of 120/72 mmHg. There were 24 windows with zero ECG lead-off samples, 78 with partial lead-off and 18 with complete lead-off.

The [aggregate report](collection-summary.pdf) and [meeting slides](collection-slides.pdf) summarize the public counts and pressure distributions. Their editable LaTeX files sit alongside the PDFs. The detailed team versions include recording-level exhibits and remain in the restricted analysis workspace.
