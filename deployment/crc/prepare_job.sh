#!/usr/bin/env bash
#$ -S /bin/bash
#$ -q long
#$ -pe smp 4
#$ -l m_mem_free=4G,h_rt=12:00:00
#$ -j y
source /software/Modules/5.6.1/init/bash
module load python/3.12.15
set -euo pipefail
umask 077
: "${BP_REPO:?Set BP_REPO}"
: "${BP_PYTHON:?Set BP_PYTHON}"
: "${BP_WORK:?Set BP_WORK to private shared storage outside the checkout}"
: "${JOB_ID:?Submit with qsub; data preparation belongs on a compute node}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
cd "$BP_REPO"
# Exercise training, checkpoint/resume, split isolation and release contracts
# on the compute node before processing the real source data.
"$BP_PYTHON" -m unittest discover -s tests -p 'test_model_v2.py' -v
exec "$BP_PYTHON" deployment/crc/prepare_data.py \
  --archive "$BP_WORK/data/pulsedb_official_subsets.zip" \
  --output "$BP_WORK/data/prepared" \
  --manifest "$BP_WORK/manifests/vitaldb-development-v1.json"
