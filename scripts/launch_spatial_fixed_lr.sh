#!/usr/bin/env bash
# Fresh S1, one idle GPU, constant learning rate throughout training.
set -euo pipefail
repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
store=/projects/xts0030/public/cxx/gaussian_mae
gpu_index=auto
epochs=50
run_dir=""
dry_run=0
while (($#)); do
    case "$1" in
        --gpu|--epochs|--outdir)
            if (($# < 2)); then echo "Missing value for $1" >&2; exit 2; fi
            case "$1" in
                --gpu) gpu_index="$2" ;;
                --epochs) epochs="$2" ;;
                --outdir) run_dir="$2" ;;
            esac
            shift 2 ;;
        --dry-run) dry_run=1; shift ;;
        --help|-h)
            echo 'Usage: bash scripts/launch_spatial_fixed_lr.sh [--gpu INDEX] [--epochs 50] [--outdir NEW_DIR] [--dry-run]'
            echo 'Default: automatically select one idle GPU; train fresh S1 with constant LR 1e-4.'
            exit 0 ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
done
[[ "$epochs" =~ ^[1-9][0-9]*$ ]] || { echo '--epochs must be positive' >&2; exit 2; }
[[ "$gpu_index" == auto || "$gpu_index" =~ ^[0-9]+$ ]] || { echo '--gpu must be a physical GPU index' >&2; exit 2; }
if [[ -z "$run_dir" ]]; then
    run_dir="$store/experiments/spatial_s1_fixedlr1e4_$(date -u +%Y%m%dT%H%M%S%NZ)"
fi
command=("$repo_dir/.venv/bin/python" -u "$repo_dir/training/train_dynamic.py"
    --image-dir "$store/celeba/img_align_celeba"
    --partition-file "$store/celeba/list_eval_partition.txt"
    --outdir "$run_dir" --model-stage intensity_ca
    --epochs "$epochs" --batch-size 4 --gradient-accumulation 8 --precision bf16
    --device cuda:0 --memory-fraction 0.10 --workers 4 --threads 4
    --seed 44 --val-seed 1044 --lr 1e-4 --min-lr 1e-4 --warmup-epochs 0
    --optimizer-betas 0.9 0.95 --weight-decay 0.05
    --val-samples 256 --vis-samples 4 --val-every 1000 --save-every 500 --log-every 20
    --count-cost 0.001 --reference-budget 512)
if ((dry_run)); then
    printf 'GPU selection: %s (idle GPU required at launch)\n' "$gpu_index"
    printf 'Command: '; printf '%q ' "${command[@]}"; printf '\n'
    exit 0
fi
test -x "$repo_dir/.venv/bin/python"
if [[ -e "$run_dir" ]]; then
    echo "Choose a new output directory: $run_dir" >&2
    exit 1
fi
# Read inventory before choosing a device; bind by UUID to avoid index remapping.
inventory="$(nvidia-smi --query-gpu=index,uuid,memory.total,memory.free --format=csv,noheader,nounits)"
busy_devices="$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader)"
selected_uuid=""
while IFS=',' read -r index uuid total free; do
    index="${index//[[:space:]]/}"
    uuid="${uuid//[[:space:]]/}"
    total="${total//[[:space:]]/}"
    free="${free//[[:space:]]/}"
    if [[ "$gpu_index" != auto && "$index" != "$gpu_index" ]]; then continue; fi
    if [[ "$busy_devices" == *"$uuid"* ]]; then continue; fi
    # Match the trainer's 10% allocator cap, with 2 GiB headroom.
    if ((free < (total + 9) / 10 + 2048)); then continue; fi
    mkdir -p "$store/experiments"
    exec 9>"$store/experiments/.spatial_fixed_lr_${uuid}.lock"
    if ! flock -n 9; then exec 9>&-; continue; fi
    selected_uuid="$uuid"
    echo "Using GPU $index ($uuid)"
    break
done <<< "$inventory"
if [[ -z "$selected_uuid" ]]; then
    echo "No idle GPU available for selection '$gpu_index'; existing training was left running." >&2
    exit 1
fi
export CUDA_VISIBLE_DEVICES="$selected_uuid"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
export TORCH_HOME="$repo_dir/.cache/torch"
export TORCH_EXTENSIONS_DIR="$repo_dir/.cache/torch_extensions"
cd "$repo_dir"
echo "Output: $run_dir"
exec "${command[@]}"
