#!/usr/bin/env bash
set -euo pipefail
countzero_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
countzero_python="${GMAE_PYTHON:-/personal_fast_storage/GMAE/.venv/bin/python}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export MAX_JOBS=2 TORCH_CUDA_ARCH_LIST=8.0
exec "$countzero_python" -u "$countzero_dir/scripts/run_1gpu.py" "$@"
