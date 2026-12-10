# Collected ECG, PPG and cuff pressure

Jingyi Guo maintains the data preparation and evaluation workflows. One ten-second window has two channels at 125 Hz. Several windows can share a cuff reading, so the principal scoring unit is a cuff-labeled recording block.

| Folder | Contents |
| --- | --- |
| [data](data/) | Converters, array schemas and aggregate inventories. Team members can reproduce the NPZ files from the restricted study ZIPs. |
| [population-evaluation](population-evaluation/) | Batch evaluation of an existing population checkpoint against cuff readings. |
| [personal-calibration](personal-calibration/) | Fits each person's correction on the first 80% of eligible cuff blocks and tests it on the remaining 20%, in time order. |

Python 3.10+ and [requirements.txt](requirements.txt) support CPU execution. Commands below run from this directory. ND_DATA is the path to the restricted NPZ, BP_MODEL is the trained release bundle or completed CRC run, and ND_RUNS is a restricted output location.

~~~sh
python -m pip install -r requirements.txt
python population-evaluation/run.py --data "$ND_DATA" --model "$BP_MODEL" --out "$ND_RUNS/population-run"
python personal-calibration/run.py --data "$ND_DATA" --model "$BP_MODEL" --out "$ND_RUNS/calibration-run"
~~~

[check_workflow.py](check_workflow.py) exercises both commands on synthetic recordings. The project's [ND storage instructions](../data/nd/README.md) apply to waveforms, cuff logs, per-person predictions and fitted adapters.

## December 10 combined collection

| Source | Received windows | Retained dual-signal windows | Retained cuff blocks | Retained study codes |
| --- | ---: | ---: | ---: | ---: |
| First acquisition export | 120 | 88 | 15 | 5 |
| Second compact export | 270 | 259 | 44 | 15 |
| Both collections | 390 | 347 | 59 | 20 |

The first 88 windows reproduce the November screened dataset. The second export supplies waveforms and cuff labels but omits the ECG contact counter and raw infrared level. Of its 270 windows, six share one inconsistent cuff entry and five have a constant ECG. The remaining 259 carry an explicit “contact QC unavailable” status. All 390 original ECG/PPG pairs are numerically distinct.

The [data preparation instructions](data/README.md) describe the combined and second-batch NumPy files, their source fields and the checks available for each. The [combined inventory](data/aggregate-20261210.json) gives the counts.

## November 30 collection

| Stage | Codes | Cuff blocks | Ten-second windows |
| --- | ---: | ---: | ---: |
| All entries in the November 30 ZIP | 6 | 20 | 120 |
| After the full ECG lead-off check | 6 | 17 | 102 |
| After both waveform checks | 5 | 15 | 88 |

All 120 paired waveforms are distinct within and across the six CSVs in Carlos's November 30 ZIP. The cuff summary uses all 20 blocks. The population workflow can score 15 blocks after ECG and optical screening. Five study codes each contribute three screened blocks. The chronological 80/20 rule fits on the first two and tests on the last, yielding ten calibration blocks and five held-out blocks.
