#!/usr/bin/env bash
set -euo pipefail
repo=/personal_fast_storage/GMAE
prior=/projects/xts0030/public/cxx/gaussian_mae/evals
out="$prior/imagenet_local_downstream_20261211"
driver="$repo/versions/imagenet_local_downstream_20261211/batch.py"
if [[ "${1:-}" == "--status" ]]; then
    cat "$out/status.json"
    tail -4 "$out/logs/master.log"
    exit
fi
exec 9>"$out/queue.lock"
flock -n 9 || { echo "Local downstream queue already active"; exit 1; }
cd "$repo"
export CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1
export TORCH_HOME="$repo/.cache/torch" TORCH_EXTENSIONS_DIR="$repo/.cache/torch_extensions_p0_eval_20261211"
runtime="$prior/imagenet_stopped7_downstream_20261205/runtime"
export LD_LIBRARY_PATH="$runtime/cpp_compat/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export PYTHONPATH="$prior/imagenet_p0_lewm3d_s3hard_and_s1fix_fixed_20261211/source:$prior/imagenet_ep100_decision_20261210/source:$runtime/python_deps"
exec "$repo/.venv/bin/python" -u "$driver"
