#!/usr/bin/env bash
# 1x8 (8-GPU) Distributed Data Parallel launcher for ImageNet-1K Count-only + Camera GMAE.
#
# Presets (4 selected experiments):
#   fixed_max1024         -> Fixed Camera + S1 Count-only (max_gaussians=1024)
#   camera_head_max1024   -> Camera Head  + S1 Count-only (max_gaussians=1024)
#   camera_head_max512    -> Camera Head  + S1 Count-only (max_gaussians=512)
#   camera_token_max1024  -> Camera Token + S1 Count-only (max_gaussians=1024)
#
# Subcommands:
#   bash launch_1x8.sh --check-only [preset]
#   bash launch_1x8.sh --status
#   bash launch_1x8.sh {fixed_max1024|camera_head_max1024|camera_head_max512|camera_token_max1024} [extra args...]
set -euo pipefail

PKG_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd -- "${PKG_DIR}/../.." && pwd)"
PYTHON_BIN="${GMAE_PYTHON:-${REPO_DIR}/.venv/bin/python}"
TORCHRUN_BIN="${GMAE_TORCHRUN:-${REPO_DIR}/.venv/bin/torchrun}"

DATA_ROOT="${GMAE_DATA_ROOT:-/projects/xts0030/public/datasets/imagenet}"
RUN_ROOT="${GMAE_RUN_ROOT:-/projects/xts0030/public/cxx/gaussian_mae/runs/imagenet1k_vitb_count_only_camera_ddp_20261202}"
INDEX_CACHE="${GMAE_INDEX_CACHE:-/projects/xts0030/public/cxx/gaussian_mae/cache/imagenet1k_index_v1.json.gz}"

EPOCHS="${GMAE_EPOCHS:-400}"
WARMUP_EPOCHS="${GMAE_WARMUP_EPOCHS:-20}"
PER_GPU_BATCH="${GMAE_PER_GPU_BATCH:-128}"
GRAD_ACCUM="${GMAE_GRAD_ACCUM:-4}"
LR="${GMAE_LR:-1e-4}"
LR_SCALING="${GMAE_LR_SCALING:-none}"
WEIGHT_DECAY="${GMAE_WEIGHT_DECAY:-0.05}"
SCALE_FACTOR="${GMAE_SCALE_FACTOR:-1.0}"
FOCAL_LENGTH="${GMAE_FOCAL_LENGTH:-150.0}"
LOSS_TARGET="${GMAE_LOSS_TARGET:-masked}"
COUNT_COST="${GMAE_COUNT_COST:-0.003}"
INITIAL_EXPECTED_COUNT="${GMAE_INITIAL_EXPECTED_COUNT:-512.0}"
REFERENCE_BUDGET="${GMAE_REFERENCE_BUDGET:-512.0}"
PRECISION="${GMAE_PRECISION:-bf16}"
WORKERS="${GMAE_WORKERS:-8}"
THREADS="${GMAE_THREADS:-4}"
SEED="${GMAE_SEED:-44}"
VAL_SEED="${GMAE_VAL_SEED:-1044}"
VAL_SAMPLES="${GMAE_VAL_SAMPLES:-4096}"

CC_TAG="$(printf '%s' "$COUNT_COST" | tr -d '.')"

ALL_PRESETS=(
    "fixed_max1024"
    "camera_head_max1024"
    "camera_head_max512"
    "camera_token_max1024"
)

resolve_preset() {
    case "$1" in
        fixed_max1024)
            VARIANT="fixed"
            MAX_GAUSSIANS="1024"
            ;;
        camera_head_max1024)
            VARIANT="camera_head"
            MAX_GAUSSIANS="1024"
            ;;
        camera_head_max512)
            VARIANT="camera_head"
            MAX_GAUSSIANS="512"
            ;;
        camera_token_max1024)
            VARIANT="camera_token"
            MAX_GAUSSIANS="1024"
            ;;
        *)
            return 1
            ;;
    esac
}

usage() {
    cat >&2 <<EOF
Usage:
  $0 {fixed_max1024|camera_head_max1024|camera_head_max512|camera_token_max1024} [extra trainer flags...]
  $0 --check-only [preset]
  $0 --status
EOF
}

if [[ $# -lt 1 ]]; then
    usage
    exit 2
fi

if [[ "$1" == "--status" ]]; then
    exec "$PYTHON_BIN" - "$RUN_ROOT" "$CC_TAG" "$SEED" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
cc_tag = sys.argv[2]
seed = sys.argv[3]
presets = ("fixed_max1024", "camera_head_max1024", "camera_head_max512", "camera_token_max1024")
rows = []
for preset in presets:
    vdir = root / f"{preset}_cc{cc_tag}_mask75_sf1_b4096_seed{seed}"
    comp = vdir / "completion.json"
    prog = vdir / "progress.json"
    fail = vdir / "failure.json"
    if comp.is_file():
        d = json.loads(comp.read_text())
        lv = d.get("last_validation") or {}
        rows.append({
            "preset": preset,
            "status": "completed",
            "epoch": d.get("full_epochs_completed"),
            "step": d.get("step"),
            "best_val_mse": d.get("best_val_mse"),
            "val_gen_k": lv.get("generated_count_mean"),
        })
    elif fail.is_file():
        d = json.loads(fail.read_text())
        rows.append({"preset": preset, "status": f"failed ({d.get('error')})"})
    elif prog.is_file():
        d = json.loads(prog.read_text())
        rows.append({
            "preset": preset,
            "status": d.get("status", "running"),
            "epoch": d.get("epoch"),
            "step": d.get("step"),
            "train_masked_mse": d.get("train_masked_mse"),
            "best_val_mse": d.get("best_val_mse"),
            "train_expected_k": d.get("train_expected_count"),
            "updated_at": d.get("updated_at"),
        })
    else:
        rows.append({"preset": preset, "status": "not_started", "epoch": 0, "step": 0})
print(json.dumps({"run_root": str(root), "presets": rows}, indent=2))
PY
fi

if [[ "$1" == "--check-only" ]]; then
    shift
    target_presets=("${ALL_PRESETS[@]}")
    if [[ $# -ge 1 ]] && resolve_preset "$1"; then
        target_presets=("$1")
        shift
    fi
    for preset in "${target_presets[@]}"; do
        resolve_preset "$preset"
        "$PYTHON_BIN" -u "${PKG_DIR}/training/train_imagenet_count_only_camera_ddp.py" \
            --check-only \
            --variant "$VARIANT" \
            --max-gaussians "$MAX_GAUSSIANS" \
            --count-cost "$COUNT_COST" \
            --initial-expected-count "$INITIAL_EXPECTED_COUNT" \
            --reference-budget "$REFERENCE_BUDGET" \
            --data-root "$DATA_ROOT" \
            --index-cache "$INDEX_CACHE" \
            --outdir "${RUN_ROOT}/${preset}_cc${CC_TAG}_mask75_sf1_b4096_seed${SEED}" \
            --epochs "$EPOCHS" \
            --warmup-epochs "$WARMUP_EPOCHS" \
            --per-gpu-batch-size "$PER_GPU_BATCH" \
            --grad-accum-steps "$GRAD_ACCUM" \
            --expected-world-size "${GMAE_EXPECTED_WORLD_SIZE:-8}" \
            --expected-effective-batch-size "${GMAE_EXPECTED_EFF_BATCH:-4096}" \
            --lr "$LR" \
            --lr-scaling "$LR_SCALING" \
            --weight-decay "$WEIGHT_DECAY" \
            --scale-factor "$SCALE_FACTOR" \
            --focal-length "$FOCAL_LENGTH" \
            --loss-target "$LOSS_TARGET" \
            --precision "$PRECISION" \
            --seed "$SEED" \
            --val-seed "$VAL_SEED" \
            --val-samples "$VAL_SAMPLES" \
            "$@"
    done
    exit 0
fi

PRESET="$1"
if ! resolve_preset "$PRESET"; then
    usage
    exit 2
fi
shift

NNODES="${NNODES:-${MLP_WORKER_NUM:-${PET_NNODES:-1}}}"
NODE_RANK="${NODE_RANK:-${MLP_ROLE_INDEX:-${MLP_TASK_INDEX:-${PET_NODE_RANK:-0}}}}"
NPROC_PER_NODE="${NPROC_PER_NODE:-${MLP_WORKER_GPU:-${PET_NPROC_PER_NODE:-8}}}"
RAW_PORT="${MASTER_PORT:-${MLP_WORKER_0_PORT:-${PET_MASTER_PORT:-29500}}}"
MASTER_PORT="${RAW_PORT%%,*}"
MASTER_ADDR="${MASTER_ADDR:-${MLP_WORKER_0_HOST:-${PET_MASTER_ADDR:-127.0.0.1}}}"

EXPECTED_WORLD_SIZE="${GMAE_EXPECTED_WORLD_SIZE:-$(( NNODES * NPROC_PER_NODE ))}"
EXPECTED_EFF_BATCH="${GMAE_EXPECTED_EFF_BATCH:-4096}"
OUTDIR="${GMAE_RUN_DIR:-${RUN_ROOT}/${PRESET}_cc${CC_TAG}_mask75_sf1_b${EXPECTED_EFF_BATCH}_seed${SEED}}"
mkdir -p "$OUTDIR"

echo "[launch_1x8] preset=${PRESET} variant=${VARIANT} max_gaussians=${MAX_GAUSSIANS} count_cost=${COUNT_COST} host=$(hostname) node_rank=${NODE_RANK}/${NNODES} nproc=${NPROC_PER_NODE} master=${MASTER_ADDR}:${MASTER_PORT} eff_batch=${EXPECTED_EFF_BATCH} outdir=${OUTDIR}"

test -x "$PYTHON_BIN"
test -x "$TORCHRUN_BIN"
test -d "${DATA_ROOT}/train"
test -d "${DATA_ROOT}/val"

export OMP_NUM_THREADS="$THREADS"
export MKL_NUM_THREADS="$THREADS"
export OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export TORCH_HOME="${REPO_DIR}/.cache/torch"
export TORCH_EXTENSIONS_DIR="${REPO_DIR}/.cache/torch_extensions_${PRESET}_node${NODE_RANK}"
export TMPDIR="${GMAE_TMPDIR:-${REPO_DIR}/.cache/tmp_${PRESET}_node${NODE_RANK}}"
mkdir -p "$OUTDIR" "$(dirname -- "$INDEX_CACHE")" "$TORCH_HOME" "$TORCH_EXTENSIONS_DIR" "$TMPDIR"

if [[ "$NNODES" == "1" ]]; then
    TORCHRUN_DIST_ARGS=(--standalone --nnodes=1 --nproc_per_node="$NPROC_PER_NODE")
else
    TORCHRUN_DIST_ARGS=(--nnodes="$NNODES" --node_rank="$NODE_RANK" --nproc_per_node="$NPROC_PER_NODE" --master_addr="$MASTER_ADDR" --master_port="$MASTER_PORT")
fi

exec "$TORCHRUN_BIN" \
    "${TORCHRUN_DIST_ARGS[@]}" \
    "${PKG_DIR}/training/train_imagenet_count_only_camera_ddp.py" \
    --variant "$VARIANT" \
    --max-gaussians "$MAX_GAUSSIANS" \
    --count-cost "$COUNT_COST" \
    --initial-expected-count "$INITIAL_EXPECTED_COUNT" \
    --reference-budget "$REFERENCE_BUDGET" \
    --data-root "$DATA_ROOT" \
    --index-cache "$INDEX_CACHE" \
    --outdir "$OUTDIR" \
    --epochs "$EPOCHS" \
    --warmup-epochs "$WARMUP_EPOCHS" \
    --per-gpu-batch-size "$PER_GPU_BATCH" \
    --grad-accum-steps "$GRAD_ACCUM" \
    --expected-world-size "$EXPECTED_WORLD_SIZE" \
    --expected-effective-batch-size "$EXPECTED_EFF_BATCH" \
    --lr "$LR" \
    --lr-scaling "$LR_SCALING" \
    --weight-decay "$WEIGHT_DECAY" \
    --scale-factor "$SCALE_FACTOR" \
    --focal-length "$FOCAL_LENGTH" \
    --loss-target "$LOSS_TARGET" \
    --precision "$PRECISION" \
    --workers "$WORKERS" \
    --threads "$THREADS" \
    --seed "$SEED" \
    --val-seed "$VAL_SEED" \
    --val-samples "$VAL_SAMPLES" \
    --auto-resume \
    "$@"
