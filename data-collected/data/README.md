# Study dataset

## Combined December 10 release

The [two-batch converter](merge_batches.py) builds the combined `recordings.npz` and the second-batch `data2/recordings.npz` from the two original ZIPs. This command runs from `data-collected/` with a restricted output directory.

~~~sh
python data/merge_batches.py --data1 "$RESTRICTED/data.zip" --data2 "$RESTRICTED/data2.zip" --out "$RESTRICTED/combined"
~~~

| Output | Contents |
| --- | --- |
| `recordings.npz` | 347 ten-second ECG/PPG windows with 59 cuff entries across 20 study codes. |
| `data2/recordings.npz` | The 259 retained windows from the compact export, with 44 cuff entries across 15 codes. |
| `window_audit.csv`, `file_summary.csv` | Every input row, its retention status, the reason for each exclusion, and a summary per source file. |
| [Aggregate inventory](aggregate-20261210.json) | Public counts for the two inputs and the combined file. A null contact-check count means the source lacks that measurement. |

**First batch.** Each window has 1,250 ECG and 1,250 PPG samples. The original contact criteria keep windows with fewer than 1,250 ECG lead-off flags and a raw infrared median of at least 1,000 counts. The 88 retained windows match the November screened file sample for sample.

**Second batch.** Each CSV contains three numbered cuff recordings with six windows apiece. The four metadata columns are `subject,recording,segment,blood_pressure`. The converter splits the pressure string into systolic and diastolic values and verifies that each recording has one consistent, ordered pressure pair. Six windows share an invalid pressure pair. Five other windows have an exactly constant ECG. All other nonconstant pairs with valid labels were retained, including low-amplitude signals. No ECG/PPG waveform pair repeats within or between the two ZIPs.

The compact PPG values are signed and fractional. Their scale and prior filtering are unconfirmed. The export omits wall times, ECG lead-off counts and raw infrared counts, so the two November contact checks cannot be reproduced. Recording and segment numbers preserve within-file order.

| Combined NPZ field | Meaning |
| --- | --- |
| `waves`, `bp` | Float64 arrays of shape `[N, 2, 1250]` (ECG then PPG, as supplied) and `[N, 2]` (systolic then diastolic, mmHg). Rows sharing `event_id` share one cuff entry. |
| `qc_status`, `batch` | `screened` for the 88 first-batch windows and `contact_qc_unavailable` for the 259 compact-export windows. The batch labels are `data1` and `data2`. |
| `subject`, `event_id` | Supplied study code and globally unique cuff-block ID. Block IDs also match between the combined file and the second-batch file. |
| `archive`, `filename`, `layout`, `csv_data_row`, `block_in_file`, `segment_in_block` | Source and position. The first CSV data row is 1. |
| `start_us`, `leadoff`, `ir_median` | Device wall time, contact-flag count, and raw IR median where recorded. The compact export uses −1, −1, and NaN for these missing fields. |
| `original_metadata` | Original metadata strings in source order. Four-field exports have three empty trailing cells. |
| `schema`, `fs_hz`, `channels` | `nd_cuff_windows_v2`, nominal 125 Hz, and ECG/PPG channel order. |

The evaluation scripts use `--quality screened` by default, selecting the 88 windows with raw contact evidence. The combined NPZ already contains the retained rows, so earlier exclusions stay excluded under every policy. For the compact export, `--quality exported` selects its 259 candidates. Model scoring in this mode uses a custom `--adapter` that handles the export's waveform scale and preprocessing. The cuff-block split can be inspected without a model:

~~~sh
python personal-calibration/run.py --data "$RESTRICTED/combined/data2/recordings.npz" --quality exported --check-only --out "$RESTRICTED/split-data2"
~~~

## Original November 30 acquisition export

The first private dataset uses `nd_cuff_windows_v1`. It preserves the numerical samples and all seven original metadata fields from each row. This folder contains the acquisition converter and the [November aggregate inventory](aggregate.json).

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
