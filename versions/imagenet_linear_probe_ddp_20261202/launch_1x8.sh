#!/usr/bin/env bash
# 1x8 (8-GPU) Distributed Data Parallel Online 90-Epoch ImageNet-1K Linear Probing launcher.
#
# Runs MAE/GMAE-standard online-augmented 90-epoch linear probing sequentially over
# the 3 completed 400-epoch ImageNet-1K ViT-Base Camera GMAE checkpoints:
#   fixed -> camera_head -> camera_token
#
# Inside ONE frozen-encoder forward pass per model, trains 5 disjoint probe heads
# simultaneously (zero shared parameters/gradients):
#   lars_mean, lars_cls, lars_mean_cls (MAE LARS blr=0.1 -> lr=1.6 @ B=4096)
#   adamw_mean, adamw_cls              (GMAE Appendix A AdamW blr=1e-4 -> lr=1.6e-3 @ B=4096)
#
# Subcommands:
#   bash launch_1x8.sh all [extra trainer flags...]
#   bash launch_1x8.sh {fixed|camera_head|camera_token} [extra trainer flags...]
#   bash launch_1x8.sh --check-only [all|fixed|camera_head|camera_token]
#   bash launch_1x8.sh --status
set -euo pipefail

PKG_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd -- "${PKG_DIR}/../.." && pwd)"
PYTHON_BIN="${GMAE_PYTHON:-${REPO_DIR}/.venv/bin/python}"
TORCHRUN_BIN="${GMAE_TORCHRUN:-${REPO_DIR}/.venv/bin/torchrun}"

DATA_ROOT="${GMAE_DATA_ROOT:-/projects/xts0030/public/datasets/imagenet}"
PRETRAIN_RUN_ROOT="${GMAE_PRETRAIN_RUN_ROOT:-/projects/xts0030/public/cxx/gaussian_mae/runs/imagenet1k_vitb_camera_ddp_20261130}"
INDEX_CACHE="${GMAE_INDEX_CACHE:-/projects/xts0030/public/cxx/gaussian_mae/cache/imagenet1k_index_v1.json.gz}"
SUITE_ROOT="${GMAE_LP_SUITE_ROOT:-/projects/xts0030/public/cxx/gaussian_mae/evals/imagenet1k_vitb_camera_20261202/online_linear_probe_90ep}"

EPOCHS="${GMAE_LP_EPOCHS:-90}"
WARMUP_EPOCHS="${GMAE_LP_WARMUP_EPOCHS:-10}"
PER_GPU_BATCH="${GMAE_LP_PER_GPU_BATCH:-512}"
GRAD_ACCUM="${GMAE_LP_GRAD_ACCUM:-1}"
VAL_BATCH="${GMAE_LP_VAL_BATCH:-512}"
PRECISION="${GMAE_LP_PRECISION:-bf16}"
WORKERS="${GMAE_LP_WORKERS:-8}"
THREADS="${GMAE_LP_THREADS:-4}"
SEED="${GMAE_LP_SEED:-44}"

ALL_VARIANTS=("fixed" "camera_head" "camera_token")

usage() {
    cat >&2 <<EOF
Usage:
  $0 {all|fixed|camera_head|camera_token} [extra trainer flags...]
  $0 --check-only [all|fixed|camera_head|camera_token]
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
    exec "$PYTHON_BIN" - "$SUITE_ROOT" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
variants = ("fixed", "camera_head", "camera_token")
rows = []
for v in variants:
    vdir = root / v
    comp = vdir / "completion.json"
    prog = vdir / "progress.json"
    fail = vdir / "failure.json"
    if comp.is_file():
        d = json.loads(comp.read_text())
        bv = d.get("best_val", {})
        rows.append({
            "variant": v,
            "status": "completed",
            "epochs": d.get("epochs_completed"),
            "elapsed_min": round((d.get("total_elapsed_sec") or 0) / 60.0, 1),
            "best_lars_mean": bv.get("lars_mean", {}).get("val_top1"),
            "best_lars_cls": bv.get("lars_cls", {}).get("val_top1"),
            "best_lars_mean_cls": bv.get("lars_mean_cls", {}).get("val_top1"),
            "best_adamw_mean": bv.get("adamw_mean", {}).get("val_top1"),
            "best_adamw_cls": bv.get("adamw_cls", {}).get("val_top1"),
        })
    elif fail.is_file():
        d = json.loads(fail.read_text())
        rows.append({"variant": v, "status": f"failed ({d.get('error')})"})
    elif prog.is_file():
        d = json.loads(prog.read_text())
        bv = d.get("best_val", {})
        rows.append({
            "variant": v,
            "status": d.get("status", "running"),
            "epoch": d.get("epoch"),
            "img_per_sec": d.get("img_per_sec"),
            "eta_min": round((d.get("eta_sec") or 0) / 60.0, 1),
            "best_lars_mean": bv.get("lars_mean", {}).get("val_top1"),
            "best_lars_cls": bv.get("lars_cls", {}).get("val_top1"),
            "best_adamw_mean": bv.get("adamw_mean", {}).get("val_top1"),
            "updated_at": d.get("updated_at"),
        })
    else:
        rows.append({"variant": v, "status": "not_started", "epoch": 0})
print(json.dumps({"suite_root": str(root), "variants": rows}, indent=2))
PY
fi

if [[ "$1" == "--check-only" ]]; then
    shift
    target_variants=("${ALL_VARIANTS[@]}")
    if [[ $# -ge 1 ]]; then
        if [[ "$1" == "all" ]]; then
            shift
        elif is_valid_variant "$1"; then
            target_variants=("$1")
            shift
        fi
    fi
    for variant in "${target_variants[@]}"; do
        "$PYTHON_BIN" -u "${PKG_DIR}/linprobe/train_imagenet_linear_probe_ddp.py" \
            --check-only \
            --variant "$variant" \
            --pretrain-run-root "$PRETRAIN_RUN_ROOT" \
            --data-root "$DATA_ROOT" \
            --index-cache "$INDEX_CACHE" \
            --suite-root "$SUITE_ROOT" \
            --epochs "$EPOCHS" \
            --warmup-epochs "$WARMUP_EPOCHS" \
            --per-gpu-batch-size "$PER_GPU_BATCH" \
            --grad-accum-steps "$GRAD_ACCUM" \
            --val-batch-size "$VAL_BATCH" \
            --expected-world-size "${GMAE_LP_EXPECTED_WORLD_SIZE:-8}" \
            --expected-effective-batch-size "${GMAE_LP_EXPECTED_EFF_BATCH:-4096}" \
            --precision "$PRECISION" \
            --seed "$SEED" \
            "$@"
    done
    exit 0
fi

TARGET="$1"
shift
if [[ "$TARGET" == "all" ]]; then
    RUN_VARIANTS=("${ALL_VARIANTS[@]}")
elif is_valid_variant "$TARGET"; then
    RUN_VARIANTS=("$TARGET")
else
    usage
    exit 2
fi

NNODES="${NNODES:-${MLP_WORKER_NUM:-${PET_NNODES:-1}}}"
NODE_RANK="${NODE_RANK:-${MLP_ROLE_INDEX:-${MLP_TASK_INDEX:-${PET_NODE_RANK:-0}}}}"
NPROC_PER_NODE="${NPROC_PER_NODE:-${MLP_WORKER_GPU:-${PET_NPROC_PER_NODE:-8}}}"
RAW_PORT="${MASTER_PORT:-${MLP_WORKER_0_PORT:-${PET_MASTER_PORT:-29510}}}"
MASTER_PORT="${RAW_PORT%%,*}"
MASTER_ADDR="${MASTER_ADDR:-${MLP_WORKER_0_HOST:-${PET_MASTER_ADDR:-127.0.0.1}}}"

EXPECTED_WORLD_SIZE="${GMAE_LP_EXPECTED_WORLD_SIZE:-$(( NNODES * NPROC_PER_NODE ))}"
EXPECTED_EFF_BATCH="${GMAE_LP_EXPECTED_EFF_BATCH:-4096}"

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
export TORCH_EXTENSIONS_DIR="${REPO_DIR}/.cache/torch_extensions_linprobe_node${NODE_RANK}"
export TMPDIR="${GMAE_TMPDIR:-${REPO_DIR}/.cache/tmp_linprobe_node${NODE_RANK}}"
mkdir -p "$SUITE_ROOT" "$(dirname -- "$INDEX_CACHE")" "$TORCH_HOME" "$TORCH_EXTENSIONS_DIR" "$TMPDIR"

if [[ "$NNODES" == "1" ]]; then
    TORCHRUN_DIST_ARGS=(--standalone --nnodes=1 --nproc_per_node="$NPROC_PER_NODE")
else
    TORCHRUN_DIST_ARGS=(--nnodes="$NNODES" --node_rank="$NODE_RANK" --nproc_per_node="$NPROC_PER_NODE" --master_addr="$MASTER_ADDR" --master_port="$MASTER_PORT")
fi

echo "[launch_linprobe_1x8] targets=(${RUN_VARIANTS[*]}) host=$(hostname) node_rank=${NODE_RANK}/${NNODES} nproc=${NPROC_PER_NODE} eff_batch=${EXPECTED_EFF_BATCH} epochs=${EPOCHS} suite_root=${SUITE_ROOT}"

for variant in "${RUN_VARIANTS[@]}"; do
    OUTDIR="${SUITE_ROOT}/${variant}"
    if [[ -f "${OUTDIR}/completion.json" ]]; then
        echo "[launch_linprobe_1x8] variant=${variant} already has completion.json; skipping."
        continue
    fi
    mkdir -p "$OUTDIR"
    echo "[launch_linprobe_1x8] === Starting variant=${variant} (outdir=${OUTDIR}) ==="
    "$TORCHRUN_BIN" \
        "${TORCHRUN_DIST_ARGS[@]}" \
        "${PKG_DIR}/linprobe/train_imagenet_linear_probe_ddp.py" \
        --variant "$variant" \
        --pretrain-run-root "$PRETRAIN_RUN_ROOT" \
        --data-root "$DATA_ROOT" \
        --index-cache "$INDEX_CACHE" \
        --suite-root "$SUITE_ROOT" \
        --outdir "$OUTDIR" \
        --epochs "$EPOCHS" \
        --warmup-epochs "$WARMUP_EPOCHS" \
        --per-gpu-batch-size "$PER_GPU_BATCH" \
        --grad-accum-steps "$GRAD_ACCUM" \
        --val-batch-size "$VAL_BATCH" \
        --expected-world-size "$EXPECTED_WORLD_SIZE" \
        --expected-effective-batch-size "$EXPECTED_EFF_BATCH" \
        --precision "$PRECISION" \
        --workers "$WORKERS" \
        --threads "$THREADS" \
        --seed "$SEED" \
        --auto-resume \
        "$@"
done

echo "[launch_linprobe_1x8] All requested variants finished cleanly."
