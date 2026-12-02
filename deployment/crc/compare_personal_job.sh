#!/usr/bin/env bash
# Exploratory random-window comparison only; no chronology is inferred.
#$ -S /bin/bash
#$ -q long
#$ -pe smp 4
#$ -l m_mem_free=4G,h_rt=02:00:00
#$ -j y
source /software/Modules/5.6.1/init/bash
module load python/3.12.15
set -euo pipefail
umask 077
: "${JOB_ID:?Submit with qsub}"
: "${BP_REPO:?Set frozen source}"
: "${BP_PYTHON:?Set environment Python}"
: "${BP_EVALUATIONS:?Set completed evaluation campaign directory}"
: "${BP_MANIFEST:?Set audited population training manifest}"
: "${BP_OUTPUT:?Set fresh private output directory}"
export OMP_NUM_THREADS="${NSLOTS:?}" MKL_NUM_THREADS="$NSLOTS" OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
cd "$BP_REPO"
exec "$BP_PYTHON" -m bp_training compare-personal-offsets \
  --a-evaluations "$BP_EVALUATIONS/A-20260923-r2" "$BP_EVALUATIONS/A-20260924-r1" "$BP_EVALUATIONS/A-20260925-r1" \
  --e-evaluations "$BP_EVALUATIONS/E-20260923-r1" "$BP_EVALUATIONS/E-20260924-r1" "$BP_EVALUATIONS/E-20260925-r1" \
  --training-manifest "$BP_MANIFEST" --output "$BP_OUTPUT"
