# Collected ECG, PPG and cuff pressure

Jingyi Guo maintains the data preparation and evaluation workflows. One ten-second window has two channels at 125 Hz. Several windows can share a cuff reading, so the principal scoring unit is a cuff-labeled recording block.

| Folder | Contents |
| --- | --- |
| [data](data/) | Data converter, array schema and aggregate inventory. The full study file resides in restricted ND storage. |
| [population-evaluation](population-evaluation/) | Batch evaluation of an existing population checkpoint against cuff readings. |
| [personal-calibration](personal-calibration/) | Fits each person's correction on the first 80% of eligible cuff blocks and tests it on the remaining 20%, in time order. |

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

The private file preserves all 120 original rows and their quality flags. Each of the four people in the screened set contributes three cuff blocks. With the per-person 80/20 rule, the first two blocks train the personal correction and the last block tests it. This yields eight training blocks and four held-out blocks. The population workflow can score all 12 screened blocks.
