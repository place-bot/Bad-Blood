# Collected ECG, PPG and cuff pressure

Jingyi Guo maintains the data preparation and evaluation workflows. One ten-second window has two channels at 125 Hz. Several windows can share a cuff reading, so the principal scoring unit is a cuff-labeled recording block.

| Folder | Contents |
| --- | --- |
| [data](data/) | Data converter, array schema and aggregate inventory. The full study file resides in restricted ND storage. |
| [population-evaluation](population-evaluation/) | Batch evaluation of an existing population checkpoint against cuff readings. |
| [personal-calibration](personal-calibration/) | A separate correction for each eligible person, evaluated on chronologically later cuff blocks. |

Python 3.10+ and [requirements.txt](requirements.txt) support CPU execution. Commands below run from this directory. ND_DATA is the path to the restricted NPZ, BP_MODEL is the trained release bundle or completed CRC run, and ND_RUNS is a restricted output location.

~~~sh
python -m pip install -r requirements.txt
python population-evaluation/run.py --data "$ND_DATA" --model "$BP_MODEL" --out "$ND_RUNS/population-run"
python personal-calibration/run.py --data "$ND_DATA" --model "$BP_MODEL" --out "$ND_RUNS/calibration-run"
~~~

[check_workflow.py](check_workflow.py) exercises both commands on synthetic recordings. The project's [ND storage instructions](../data/nd/README.md) apply to waveforms, cuff logs, per-person predictions and fitted adapters.

## November 30 collection

| Stage | Codes | Cuff blocks | Ten-second windows |
| --- | ---: | ---: | ---: |
| Received | 6 | 20 | 120 |
| After setting aside conflicting cuff labels | 5 | 17 | 102 |
| After removing full ECG lead-off | 5 | 14 | 84 |
| After the optical-level check | 4 | 12 | 71 |

The private file preserves all 120 original rows and the flags behind these counts. Default personal calibration needs six earlier cuff blocks and at least one later block per person. This snapshot has zero eligible people at that budget. The population workflow can score eligible recordings without personal enrollment.
