#!/usr/bin/env bash
# Run one matched camera variant in the foreground.  Set GMAE_RUN_DIR to
# resume or place the result elsewhere; do not reuse an existing run directory
# without passing --resume through to the Python runner.
set -euo pipefail

variant="${1:-}"
if [[ "$variant" != "fixed" && "$variant" != "camera_head" && "$variant" != "camera_token" ]]; then
    echo "usage: $0 {fixed|camera_head|camera_token} [runner options]" >&2
    exit 2
fi
shift

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="$repo_dir/.venv/bin/python"
data_dir="${GMAE_DATA_DIR:-/projects/xts0030/public/cxx/gaussian_mae/celeba}"
run_root="${GMAE_CAMERA_RUN_ROOT:-/projects/xts0030/public/cxx/gaussian_mae/runs/gmae_camera_variants_mse_only_20261122}"
run_dir="${GMAE_RUN_DIR:-$run_root/${variant}_epochval_seed44_b32_v1}"
epochs="${GMAE_EPOCHS:-200}"
batch_size="${GMAE_BATCH_SIZE:-32}"
precision="${GMAE_PRECISION:-bf16}"
memory_fraction="${GMAE_MEMORY_FRACTION:-0.20}"
workers="${GMAE_WORKERS:-4}"
threads="${GMAE_THREADS:-4}"
val_samples="${GMAE_VAL_SAMPLES:-256}"
lr_drop_epoch="${GMAE_LR_DROP_EPOCH:-100}"
lr_drop_factor="${GMAE_LR_DROP_FACTOR:-0.5}"
early_stopping_patience="${GMAE_EARLY_STOPPING_PATIENCE:-15}"
camera_dim="${GMAE_CAMERA_DIM:-384}"
camera_heads="${GMAE_CAMERA_HEADS:-6}"
camera_reader_depth="${GMAE_CAMERA_READER_DEPTH:-1}"
camera_trunk_depth="${GMAE_CAMERA_TRUNK_DEPTH:-4}"
camera_iterations="${GMAE_CAMERA_ITERATIONS:-4}"
camera_mlp_ratio="${GMAE_CAMERA_MLP_RATIO:-4.0}"
camera_layer_scale_init="${GMAE_CAMERA_LAYER_SCALE_INIT:-0.01}"
camera_dropout="${GMAE_CAMERA_DROPOUT:-0.0}"
lock_file="${GMAE_CAMERA_LOCK_FILE:-$repo_dir/runs/.celeba_camera_variants_training.lock}"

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

mkdir -p "$repo_dir/runs" "$run_dir" "$(dirname -- "$lock_file")"
exec 9>"$lock_file"
if ! flock -n 9; then
    echo 'Another matched CelebA camera-variant training process holds the project lock.' >&2
    exit 1
fi

export OMP_NUM_THREADS="$threads"
export MKL_NUM_THREADS="$threads"
export TORCH_HOME="$repo_dir/.cache/torch"
export TORCH_EXTENSIONS_DIR="$repo_dir/.cache/torch_extensions"
export PYTHONUNBUFFERED=1
cd "$repo_dir"

exec "$python_bin" -u repro/train_celeba_camera_variants.py \
    --variant "$variant" \
    --image-dir "$data_dir/img_align_celeba" \
    --partition-file "$data_dir/list_eval_partition.txt" \
    --outdir "$run_dir" \
    --epochs "$epochs" \
    --batch-size "$batch_size" \
    --precision "$precision" \
    --device cuda:0 \
    --memory-fraction "$memory_fraction" \
    --seed 44 \
    --val-seed 1044 \
    --workers "$workers" \
    --threads "$threads" \
    --lr 1e-4 \
    --lr-drop-epoch "$lr_drop_epoch" \
    --lr-drop-factor "$lr_drop_factor" \
    --early-stopping-patience "$early_stopping_patience" \
    --weight-decay 0.01 \
    --val-samples "$val_samples" \
    --vis-samples 4 \
    --log-every 100 \
    --save-every 1000 \
    --camera-dim "$camera_dim" \
    --camera-heads "$camera_heads" \
    --camera-reader-depth "$camera_reader_depth" \
    --camera-trunk-depth "$camera_trunk_depth" \
    --camera-iterations "$camera_iterations" \
    --camera-mlp-ratio "$camera_mlp_ratio" \
    --camera-layer-scale-init "$camera_layer_scale_init" \
    --camera-dropout "$camera_dropout" \
    --epoch-end-only \
    "$@"
