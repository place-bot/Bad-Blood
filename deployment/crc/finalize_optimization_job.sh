#!/usr/bin/env bash
#$ -S /bin/bash
#$ -q long
#$ -pe smp 1
#$ -l m_mem_free=4G,h_rt=02:00:00
#$ -j y
source /software/Modules/5.6.1/init/bash
module load python/3.12.15
set -euo pipefail
umask 077
: "${JOB_ID:?Submit with qsub}"
: "${BP_REPO:?Set frozen source}"
: "${BP_PYTHON:?Set environment Python}"
: "${BP_EXPERIMENT:?Set completed optimization output}"
: "${BP_OUTPUT:?Set fresh private release output}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
cd "$BP_REPO"
exec "$BP_PYTHON" -m bp_training finalize-optimization --experiment "$BP_EXPERIMENT" --output "$BP_OUTPUT"
