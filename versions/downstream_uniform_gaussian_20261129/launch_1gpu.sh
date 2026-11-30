#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="${TASK_ROOT}/run/matplotlib" TORCH_EXTENSIONS_DIR="${TASK_ROOT}/run/torch_extensions"
case "${1:-}" in
  --prepare-cpu) exec "${TASK_ROOT}/env/bin/python" -u "${TASK_ROOT}/source/prepare_cpu.py" ;;
  --check-only|--status) exec "${TASK_ROOT}/env/bin/python" -u "${TASK_ROOT}/source/controller.py" "$@" ;;
esac
GMAE_BOUND_GPU="$("${TASK_ROOT}/env/bin/python" "${TASK_ROOT}/source/bind_gpu.py")"
export CUDA_VISIBLE_DEVICES="${GMAE_BOUND_GPU}" GMAE_EVAL_GPU_UUID="${GMAE_BOUND_GPU}"
exec "${TASK_ROOT}/env/bin/python" -u "${TASK_ROOT}/source/exclusive_entry.py" "$@"
