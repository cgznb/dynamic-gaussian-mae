#!/usr/bin/env bash
set -euo pipefail
task_package="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
task_root=/projects/xts0030/public/cxx/gaussian_mae/evals/imagenet_stopped7_downstream_20261205
task_python="${GMAE_PYTHON:-/personal_fast_storage/GMAE/.venv/bin/python}"
export GMAE_DOWNSTREAM_ROOT="$task_root" GMAE_SPLIT_ROLE=helper
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export TORCH_HOME=/personal_fast_storage/GMAE/.cache/torch
export MPLCONFIGDIR="${task_root}/parallel_split_20261206/runtime/matplotlib"
export TORCH_EXTENSIONS_DIR="${task_root}/runtime/torch_extensions"
export GMAE_BSDS_VENDOR="${task_root}/runtime/py-bsds500"
export LD_LIBRARY_PATH="${task_root}/runtime/cpp_compat/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export PYTHONPATH="${task_root}/runtime/python_deps:${task_root}/source${PYTHONPATH:+:${PYTHONPATH}}"
exec "$task_python" -u "${task_package}/helper_runner.py" "$@"
