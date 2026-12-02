#!/usr/bin/env bash
#$ -S /bin/bash
#$ -q gpu@@crc_gpu
#$ -pe smp 4
#$ -l gpu_card=1,m_mem_free=4G,h_rt=04:00:00
#$ -j y
source /software/Modules/5.6.1/init/bash
module load python/3.12.15
set -euo pipefail
umask 077
: "${JOB_ID:?Submit with qsub}"
: "${BP_REPO:?Set frozen source}"
: "${BP_PYTHON:?Set environment Python}"
: "${BP_RUNS:?Set population run root}"
: "${BP_OUTPUT:?Set fresh private experiment output}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
CUDA_VISIBLE_DEVICES=$("$BP_PYTHON" "$BP_REPO/deployment/crc/gpu_binding.py")
export CUDA_VISIBLE_DEVICES
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
cd "$BP_REPO"
exec "$BP_PYTHON" -m bp_training optimize-personal \
  --runs "$BP_RUNS/A-20260923-r2" "$BP_RUNS/A-20260924-r1" "$BP_RUNS/A-20260925-r1" \
  --output "$BP_OUTPUT"
