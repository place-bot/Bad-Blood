#!/usr/bin/env bash
# Run inside your allocated GPU job, after activating the CUDA environment.
# Usage: MANIFEST=/path/manifest.json RUN_ROOT=/path/runs bash crc/train_source_models.sh
# Optional: TRAIN_PAIR=1 (default 0), RESUME=1, PYTHON=/path/python, DEVICE=cpu
set -euo pipefail
: "${MANIFEST:?Set MANIFEST to your prepared-data manifest}"
: "${RUN_ROOT:?Set RUN_ROOT to a new experiment directory}"
TASK_PYTHON="${PYTHON:-python}"
TASK_DEVICE="${DEVICE:-cuda}"
TASK_RESUME=()
if [[ "${RESUME:-0}" == 1 ]]; then TASK_RESUME=(--resume); fi
cd "$(dirname "$0")/.."
for mode in ppg dual; do
  for seed in 42 43 44; do
    pop="$RUN_ROOT/${mode}_seed${seed}"
    pair="$RUN_ROOT/${mode}_pair_seed${seed}"
    args=()
    if [[ -f "$pop/run.json" ]]; then args=("${TASK_RESUME[@]}"); fi
    "$TASK_PYTHON" src/train.py train --stage population --config "configs/$mode.json" \
      --manifest "$MANIFEST" --seed "$seed" --device "$TASK_DEVICE" --output "$pop" "${args[@]}"
    if [[ "${TRAIN_PAIR:-0}" == 1 ]]; then
      args=()
      if [[ -f "$pair/run.json" ]]; then args=("${TASK_RESUME[@]}"); fi
      "$TASK_PYTHON" src/train.py train --stage pair --config "configs/$mode.json" \
        --manifest "$MANIFEST" --seed "$seed" --device "$TASK_DEVICE" --output "$pair" \
        --population "$pop/best.pt" "${args[@]}"
    fi
  done
done
