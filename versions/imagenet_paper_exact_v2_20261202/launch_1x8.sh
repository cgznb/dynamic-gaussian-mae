#!/usr/bin/env bash
# 1x8 (8-GPU) DDP launcher for Paper-Exact v2 ImageNet-1K ViT-Base Pinhole GMAE
# across ALL 3 camera variants: fixed, camera_head, camera_token.
#
# Subcommands:
#   bash launch_1x8.sh --check-only [fixed|camera_head|camera_token]
#   bash launch_1x8.sh --status
#   bash launch_1x8.sh {fixed|camera_head|camera_token} [extra trainer flags...]
set -euo pipefail

PKG_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd -- "${PKG_DIR}/../.." && pwd)"
PYTHON_BIN="${GMAE_PYTHON:-${REPO_DIR}/.venv/bin/python}"
TORCHRUN_BIN="${GMAE_TORCHRUN:-${REPO_DIR}/.venv/bin/torchrun}"

DATA_ROOT="${GMAE_DATA_ROOT:-/projects/xts0030/public/datasets/imagenet}"
RUN_ROOT="${GMAE_RUN_ROOT:-/projects/xts0030/public/cxx/gaussian_mae/runs/imagenet1k_vitb_paper_exact_v2_pinhole_20261202}"
INDEX_CACHE="${GMAE_INDEX_CACHE:-/projects/xts0030/public/cxx/gaussian_mae/cache/imagenet1k_index_v1.json.gz}"

EPOCHS="${GMAE_EPOCHS:-400}"
WARMUP_EPOCHS="${GMAE_WARMUP_EPOCHS:-20}"
PER_GPU_BATCH="${GMAE_PER_GPU_BATCH:-128}"
GRAD_ACCUM="${GMAE_GRAD_ACCUM:-4}"
LR="${GMAE_LR:-1e-4}"
LR_SCALING="${GMAE_LR_SCALING:-mae256}"
CAMERA_LR_SCALE="${GMAE_CAMERA_LR_SCALE:-0.1}"
WEIGHT_DECAY="${GMAE_WEIGHT_DECAY:-0.05}"
CLIP_GRAD_NORM="${GMAE_CLIP_GRAD_NORM:-1.0}"
SCALE_FACTOR="${GMAE_SCALE_FACTOR:-1.0}"
CAMERA_MODEL="${GMAE_CAMERA_MODEL:-pinhole}"
CAMERA_Z="${GMAE_CAMERA_Z:-5.0}"
FOCAL_LENGTH="${GMAE_FOCAL_LENGTH:-560.0}"
QUAT_ACTIVATION="${GMAE_QUAT_ACTIVATION:-sigmoid}"
LOSS_TARGET="${GMAE_LOSS_TARGET:-masked}"
PRECISION="${GMAE_PRECISION:-bf16}"
WORKERS="${GMAE_WORKERS:-8}"
THREADS="${GMAE_THREADS:-4}"
SEED="${GMAE_SEED:-44}"
VAL_SEED="${GMAE_VAL_SEED:-1044}"
VAL_SAMPLES="${GMAE_VAL_SAMPLES:-4096}"

ALL_VARIANTS=("fixed" "camera_head" "camera_token")

usage() {
    cat >&2 <<EOF
Usage:
  $0 {fixed|camera_head|camera_token} [extra trainer flags...]
  $0 --check-only [fixed|camera_head|camera_token]
  $0 --status
EOF
}

is_valid_variant() {
    case "$1" in
        fixed|camera_head|camera_token) return 0 ;;
        *) return 1 ;;
    esac
}

if [[ $# -lt 1 ]]; then
    usage
    exit 2
fi

if [[ "$1" == "--status" ]]; then
    exec "$PYTHON_BIN" - "$RUN_ROOT" "$SEED" <<'PY'
import json, sys
from pathlib import Path

root = Path(sys.argv[1])
seed = sys.argv[2]
rows = []
for v in ("fixed", "camera_head", "camera_token"):
    vdir = root / f"{v}_vitb_pinhole560_pe2_b4096_seed{seed}"
    comp, prog, fail = vdir / "completion.json", vdir / "progress.json", vdir / "failure.json"
    if comp.is_file():
        d = json.loads(comp.read_text())
        rows.append({"variant": v, "status": "completed", "epoch": d.get("full_epochs_completed"), "step": d.get("step"), "best_val_mse": d.get("best_val_mse")})
    elif fail.is_file():
        d = json.loads(fail.read_text())
        rows.append({"variant": v, "status": f"failed ({d.get('error')})"})
    elif prog.is_file():
        d = json.loads(prog.read_text())
        rows.append({"variant": v, "status": d.get("status", "running"), "epoch": d.get("epoch"), "step": d.get("step"), "lr": d.get("lr"), "train_masked_mse": d.get("train_masked_mse"), "best_val_mse": d.get("best_val_mse"), "updated_at": d.get("updated_at")})
    else:
        rows.append({"variant": v, "status": "not_started", "epoch": 0, "step": 0})
print(json.dumps({"run_root": str(root), "variants": rows}, indent=2))
PY
fi

if [[ "$1" == "--check-only" ]]; then
    shift
    target_variants=("${ALL_VARIANTS[@]}")
    if [[ $# -ge 1 ]] && is_valid_variant "$1"; then
        target_variants=("$1")
        shift
    fi
    for v in "${target_variants[@]}"; do
        "$PYTHON_BIN" -u "${PKG_DIR}/training/train_imagenet_paper_exact_v2_ddp.py" \
            --check-only \
            --variant "$v" \
            --data-root "$DATA_ROOT" \
            --index-cache "$INDEX_CACHE" \
            --outdir "${RUN_ROOT}/${v}_vitb_pinhole560_pe2_b4096_seed${SEED}" \
            --epochs "$EPOCHS" \
            --warmup-epochs "$WARMUP_EPOCHS" \
            --per-gpu-batch-size "$PER_GPU_BATCH" \
            --grad-accum-steps "$GRAD_ACCUM" \
            --expected-world-size "${GMAE_EXPECTED_WORLD_SIZE:-8}" \
            --expected-effective-batch-size "${GMAE_EXPECTED_EFF_BATCH:-4096}" \
            --lr "$LR" \
            --lr-scaling "$LR_SCALING" \
            --camera-lr-scale "$CAMERA_LR_SCALE" \
            --weight-decay "$WEIGHT_DECAY" \
            --scale-factor "$SCALE_FACTOR" \
            --camera-model "$CAMERA_MODEL" \
            --camera-z "$CAMERA_Z" \
            --focal-length "$FOCAL_LENGTH" \
            --quat-activation "$QUAT_ACTIVATION" \
            --normalize-encoder-input \
            --randaugment \
            --loss-target "$LOSS_TARGET" \
            --precision "$PRECISION" \
            --seed "$SEED" \
            --val-seed "$VAL_SEED" \
            --val-samples "$VAL_SAMPLES" \
            "$@"
    done
    exit 0
fi

VARIANT="$1"
if ! is_valid_variant "$VARIANT"; then
    usage
    exit 2
fi
shift

NNODES="${NNODES:-${MLP_WORKER_NUM:-${PET_NNODES:-1}}}"
NODE_RANK="${NODE_RANK:-${MLP_ROLE_INDEX:-${MLP_TASK_INDEX:-${PET_NODE_RANK:-0}}}}"
NPROC_PER_NODE="${NPROC_PER_NODE:-${MLP_WORKER_GPU:-${PET_NPROC_PER_NODE:-8}}}"
RAW_PORT="${MASTER_PORT:-${MLP_WORKER_0_PORT:-${PET_MASTER_PORT:-29520}}}"
MASTER_PORT="${RAW_PORT%%,*}"
MASTER_ADDR="${MASTER_ADDR:-${MLP_WORKER_0_HOST:-${PET_MASTER_ADDR:-127.0.0.1}}}"

EXPECTED_WORLD_SIZE="${GMAE_EXPECTED_WORLD_SIZE:-$(( NNODES * NPROC_PER_NODE ))}"
EXPECTED_EFF_BATCH="${GMAE_EXPECTED_EFF_BATCH:-4096}"
OUTDIR="${GMAE_RUN_DIR:-${RUN_ROOT}/${VARIANT}_vitb_pinhole560_pe2_b${EXPECTED_EFF_BATCH}_seed${SEED}}"
mkdir -p "$OUTDIR"

echo "[launch_pe2_1x8] variant=${VARIANT} camera=${CAMERA_MODEL}(z=${CAMERA_Z},fx=${FOCAL_LENGTH}) lr_scaling=${LR_SCALING} host=$(hostname) node_rank=${NODE_RANK}/${NNODES} nproc=${NPROC_PER_NODE} eff_batch=${EXPECTED_EFF_BATCH} outdir=${OUTDIR}"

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
export TORCH_EXTENSIONS_DIR="${REPO_DIR}/.cache/torch_extensions_pe2_${VARIANT}_node${NODE_RANK}"
export TMPDIR="${GMAE_TMPDIR:-${REPO_DIR}/.cache/tmp_pe2_${VARIANT}_node${NODE_RANK}}"
mkdir -p "$OUTDIR" "$(dirname -- "$INDEX_CACHE")" "$TORCH_HOME" "$TORCH_EXTENSIONS_DIR" "$TMPDIR"

if [[ "$NNODES" == "1" ]]; then
    TORCHRUN_DIST_ARGS=(--standalone --nnodes=1 --nproc_per_node="$NPROC_PER_NODE")
else
    TORCHRUN_DIST_ARGS=(--nnodes="$NNODES" --node_rank="$NODE_RANK" --nproc_per_node="$NPROC_PER_NODE" --master_addr="$MASTER_ADDR" --master_port="$MASTER_PORT")
fi

exec "$TORCHRUN_BIN" \
    "${TORCHRUN_DIST_ARGS[@]}" \
    "${PKG_DIR}/training/train_imagenet_paper_exact_v2_ddp.py" \
    --variant "$VARIANT" \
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
    --camera-lr-scale "$CAMERA_LR_SCALE" \
    --weight-decay "$WEIGHT_DECAY" \
    --clip-grad-norm "$CLIP_GRAD_NORM" \
    --scale-factor "$SCALE_FACTOR" \
    --camera-model "$CAMERA_MODEL" \
    --camera-z "$CAMERA_Z" \
    --focal-length "$FOCAL_LENGTH" \
    --quat-activation "$QUAT_ACTIVATION" \
    --normalize-encoder-input \
    --randaugment \
    --loss-target "$LOSS_TARGET" \
    --precision "$PRECISION" \
    --workers "$WORKERS" \
    --threads "$THREADS" \
    --seed "$SEED" \
    --val-seed "$VAL_SEED" \
    --val-samples "$VAL_SAMPLES" \
    --auto-resume \
    "$@"
