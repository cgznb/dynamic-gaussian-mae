#!/usr/bin/env bash
# Independent experiment; does not acquire the original CelebA training lock.
set -euo pipefail
repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
experiment_root="${GMAE_INTENSITY_ROOT:-/projects/xts0030/public/cxx/gaussian_mae/experiments/intensity_poisson_20261105}"
data_dir="${GMAE_DATA_DIR:-/projects/xts0030/public/cxx/gaussian_mae/celeba}"
run_dir="${GMAE_INTENSITY_RUN_DIR:-$experiment_root/pilot_2ep_seed44_b32_v1}"
parent_checkpoint="${GMAE_INTENSITY_PARENT:-$experiment_root/parent/baseline_2ep_last.pt}"
gpu_index="${GMAE_INTENSITY_GPU:-0}"
test -x "$repo_dir/.venv/bin/python"
test -s "$parent_checkpoint"
mkdir -p "$experiment_root" "$run_dir"
exec 9>"$experiment_root/.training.lock"
if ! flock -n 9; then
    echo 'An intensity experiment already holds the independent training lock.' >&2
    exit 1
fi
export CUDA_VISIBLE_DEVICES="$gpu_index"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export TORCH_HOME="$repo_dir/.cache/torch"
export TORCH_EXTENSIONS_DIR="$repo_dir/.cache/torch_extensions"
export PYTHONUNBUFFERED=1
cd "$repo_dir"
initialization=(--init-from "$parent_checkpoint")
if [[ -f "$run_dir/last.pt" ]]; then
    initialization=(--resume "$run_dir/last.pt")
fi
exec "$repo_dir/.venv/bin/python" -u repro/train_intensity_celeba.py \
    --image-dir "$data_dir/img_align_celeba" \
    --partition-file "$data_dir/list_eval_partition.txt" \
    --outdir "$run_dir" --epochs 2 --batch-size 32 --precision bf16 \
    --seed 44 --workers 4 --threads 4 --memory-fraction 0.70 \
    --val-samples 256 "${initialization[@]}" "$@"
