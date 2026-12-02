#!/usr/bin/env bash
# CPU-only prediction/evaluation of completed runs. Submit a copy of this script.
#$ -S /bin/bash
#$ -q long
#$ -pe smp 4
#$ -l m_mem_free=4G,h_rt=12:00:00
#$ -j y
source /software/Modules/5.6.1/init/bash
module load python/3.12.15
set -euo pipefail
umask 077
: "${JOB_ID:?Submit campaign evaluation with qsub}"
: "${BP_REPO:?Set the frozen source snapshot}"
: "${BP_PYTHON:?Set the verified environment Python}"
: "${BP_CAMPAIGN_RECORD:?Set the explicit campaign submission record}"
: "${BP_EVALUATION_OUTPUT:?Set a fresh private output directory}"
export OMP_NUM_THREADS="${NSLOTS:?}" MKL_NUM_THREADS="$NSLOTS" OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1
cd "$BP_REPO"
exec "$BP_PYTHON" - "$BP_CAMPAIGN_RECORD" "$BP_EVALUATION_OUTPUT" <<'PY'
import json
import os
from pathlib import Path
import sys
from bp_training.campaign import evaluate_campaign

record_path, output = map(Path, sys.argv[1:])
record = json.loads(record_path.read_text())
names = [record['completed_baseline']] + record['planned_runs']
if any(not isinstance(n, str) or Path(n).name != n or n in ('.', '..') for n in names):
    raise ValueError('Invalid campaign run names')
root = record_path.parent.parent / 'runs'
runs = [root / name for name in names]
for run in runs:
    config = json.loads((run / 'config.json').read_text())
    if config['threads'] > int(os.environ['NSLOTS']):
        raise ValueError('Evaluation threads exceed scheduler allocation')
print(json.dumps(evaluate_campaign(runs, output), indent=2), flush=True)
PY
