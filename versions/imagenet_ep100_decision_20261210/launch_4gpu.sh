#!/usr/bin/env bash
set -euo pipefail
root=/projects/xts0030/public/cxx/gaussian_mae/evals/imagenet_ep100_decision_20261210
repo=/personal_fast_storage/GMAE
runtime=/projects/xts0030/public/cxx/gaussian_mae/evals/imagenet_stopped7_downstream_20261205/runtime
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export GMAE_BSDS_VENDOR="$runtime/py-bsds500"
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
export LD_LIBRARY_PATH="$runtime/cpp_compat/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$root/source/unified:$runtime/python_deps${PYTHONPATH:+:$PYTHONPATH}"
export TORCH_HOME="$repo/.cache/torch"
export MPLCONFIGDIR=/tmp/gmae_ep100_mpl
mkdir -p "$MPLCONFIGDIR"
cd "$root/source"
sha256sum --quiet -c "$root/source_files.sha256"
nvidia-smi --query-gpu=index,uuid,name,memory.total --format=csv > "$root/logs/gpus.csv"
exec "$repo/.venv/bin/python" -u "$root/source/run.py"
