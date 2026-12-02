#!/usr/bin/env bash
# Notre Dame general-access GPUs; m_mem_free is per CPU slot (16 GiB total).
#$ -S /bin/bash
#$ -q gpu@@crc_gpu
#$ -pe smp 4
#$ -l gpu_card=1,m_mem_free=4G,h_rt=96:00:00
#$ -j y
source /software/Modules/5.6.1/init/bash
module load python/3.12.15
set -euo pipefail
umask 077
: "${JOB_ID:?Submit with qsub; do not train on the login node}"
: "${BP_REPO:?Set BP_REPO}"
# CRC exports gpuN; cgroup isolation can renumber the visible GPU index.
# Match the allocated device minor to its UUID; never default to GPU zero.
: "${BP_PYTHON:?Set BP_PYTHON}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
CUDA_VISIBLE_DEVICES=$("$BP_PYTHON" "$BP_REPO/deployment/crc/gpu_binding.py")
export CUDA_VISIBLE_DEVICES
export OMP_NUM_THREADS="${NSLOTS:?}" MKL_NUM_THREADS="$NSLOTS" OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1
printf 'job=%s host=%s slots=%s gpu=%s\n' "$JOB_ID" "$(hostname)" "$NSLOTS" "$CUDA_VISIBLE_DEVICES"
nvidia-smi --id="$CUDA_VISIBLE_DEVICES" --query-gpu=name,uuid,driver_version,memory.total --format=csv
exec bash "$BP_REPO/deployment/crc/run_job.sh"
