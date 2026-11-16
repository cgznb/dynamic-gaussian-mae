#!/usr/bin/env bash
# Run in the foreground; use nohup from a terminal for a detached training job.
set -euo pipefail
repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="$repo_dir/.venv/bin/python"
data_dir="${GMAE_DATA_DIR:-/projects/xts0030/public/cxx/gaussian_mae/celeba}"
run_dir="${GMAE_RUN_DIR:-$repo_dir/runs/celeba_2ep_seed44_b32_v1}"
gpu_index="${GMAE_GPU:-1}"
batch_size="${GMAE_BATCH_SIZE:-32}"

test -x "$python_bin"
test -d "$data_dir/img_align_celeba"
test -s "$data_dir/list_eval_partition.txt"
"$python_bin" - "$data_dir/download_receipt.json" <<'PY'
import json
import sys
from pathlib import Path

receipt = json.loads(Path(sys.argv[1]).read_text())
assert receipt['status'] == 'complete'
assert receipt['image_count'] == 202599
assert receipt['all_zip_entry_crcs_verified']
assert receipt['archive']['md5'] == '00d2c5bc6d35e252742224ab0c1e8fcb'
assert receipt['official_partition']['md5'] == 'd32c9cbf5e040fd4025c592c306e6668'
PY
mkdir -p "$repo_dir/runs" "$run_dir"
exec 9>"$repo_dir/runs/.celeba_training.lock"
if ! flock -n 9; then
    echo 'Another CelebA training process holds this project lock.' >&2
    exit 1
fi

export CUDA_VISIBLE_DEVICES="$gpu_index"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export TORCH_HOME="$repo_dir/.cache/torch"
export TORCH_EXTENSIONS_DIR="$repo_dir/.cache/torch_extensions"
export PYTHONUNBUFFERED=1
cd "$repo_dir"

# A100 GPU 1 already hosts another job. Keep this run within 20% of device
# memory; actual usage is checked in the smoke run before launching this job.
exec "$python_bin" -u repro/train_celeba.py \
    --image-dir "$data_dir/img_align_celeba" \
    --partition-file "$data_dir/list_eval_partition.txt" \
    --outdir "$run_dir" \
    --epochs 2 --batch-size "$batch_size" --precision bf16 \
    --seed 44 --workers 4 --threads 4 --memory-fraction 0.20 \
    --val-samples 256 "$@"
