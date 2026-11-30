#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${GMAE_PYTHON:-/personal_fast_storage/GMAE/.venv/bin/python}"

export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export MAX_JOBS=2 TORCH_CUDA_ARCH_LIST=8.0

# Interleaved max512 + max1024 order so each of the 2 GPUs runs one 512 and one 1024 task.
exec "${PYTHON}" -u "${ROOT}/scripts/run_suite.py" \
  --outdir "/projects/xts0030/public/cxx/gaussian_mae/experiments/count_only_camera_12tasks_20261129/job_2gpu_token" \
  --slots-per-gpu 2 \
  --memory-fraction 0.40 \
  --tasks \
    camera_token_max512_cc0 \
    camera_token_max1024_cc0 \
    camera_token_max512_cc0001 \
    camera_token_max1024_cc0001 \
  "$@"
