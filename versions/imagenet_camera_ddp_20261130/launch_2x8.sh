#!/usr/bin/env bash
# 2x8 (16-GPU) Distributed Data Parallel launcher for ImageNet-1K Camera GMAE.
#
# Supports:
#   - Volcengine MLP custom distributed PyTorch jobs (MLP_WORKER_NUM / MLP_ROLE_INDEX / MLP_WORKER_0_HOST / MLP_WORKER_0_PORT)
#   - Kubeflow / PyTorchJob (PET_*)
#   - SLURM (SLURM_NNODES / SLURM_NODEID)
#   - Manual multi-node invocation (NNODES=2 NODE_RANK=0/1 MASTER_ADDR=... bash launch_2x8.sh fixed)
#
# Subcommands:
#   bash launch_2x8.sh --check-only [fixed|camera_head|camera_token]
#   bash launch_2x8.sh --status
#   bash launch_2x8.sh {fixed|camera_head|camera_token} [extra trainer args...]
set -euo pipefail

PKG_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd -- "${PKG_DIR}/../.." && pwd)"
PYTHON_BIN="${GMAE_PYTHON:-${REPO_DIR}/.venv/bin/python}"
TORCHRUN_BIN="${GMAE_TORCHRUN:-${REPO_DIR}/.venv/bin/torchrun}"

DATA_ROOT="${GMAE_DATA_ROOT:-/projects/xts0030/public/datasets/imagenet}"
RUN_ROOT="${GMAE_RUN_ROOT:-/projects/xts0030/public/cxx/gaussian_mae/runs/imagenet1k_vitb_camera_ddp_20261130}"
INDEX_CACHE="${GMAE_INDEX_CACHE:-/projects/xts0030/public/cxx/gaussian_mae/cache/imagenet1k_index_v1.json.gz}"

EPOCHS="${GMAE_EPOCHS:-400}"
WARMUP_EPOCHS="${GMAE_WARMUP_EPOCHS:-20}"
PER_GPU_BATCH="${GMAE_PER_GPU_BATCH:-128}"
GRAD_ACCUM="${GMAE_GRAD_ACCUM:-2}"
LR="${GMAE_LR:-1e-4}"
LR_SCALING="${GMAE_LR_SCALING:-none}"
WEIGHT_DECAY="${GMAE_WEIGHT_DECAY:-0.05}"
SCALE_FACTOR="${GMAE_SCALE_FACTOR:-1.0}"
FOCAL_LENGTH="${GMAE_FOCAL_LENGTH:-150.0}"
LOSS_TARGET="${GMAE_LOSS_TARGET:-masked}"
PRECISION="${GMAE_PRECISION:-bf16}"
WORKERS="${GMAE_WORKERS:-8}"
THREADS="${GMAE_THREADS:-4}"
SEED="${GMAE_SEED:-44}"
VAL_SEED="${GMAE_VAL_SEED:-1044}"
VAL_SAMPLES="${GMAE_VAL_SAMPLES:-4096}"

usage() {
    cat >&2 <<EOF
Usage:
  $0 {fixed|camera_head|camera_token} [extra trainer flags...]
  $0 --check-only [fixed|camera_head|camera_token]
  $0 --status
EOF
}

if [[ $# -lt 1 ]]; then
    usage
    exit 2
fi

if [[ "$1" == "--status" ]]; then
    exec "$PYTHON_BIN" - "$RUN_ROOT" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
variants = ("fixed", "camera_head", "camera_token")
rows = []
for v in variants:
    vdir = root / f"{v}_vitb_mask75_sf1_b4096_seed44"
    comp = vdir / "completion.json"
    prog = vdir / "progress.json"
    fail = vdir / "failure.json"
    if comp.is_file():
        d = json.loads(comp.read_text())
        rows.append((v, "completed", d.get("full_epochs_completed"), d.get("step"), d.get("best_val_mse")))
    elif fail.is_file():
        d = json.loads(fail.read_text())
        rows.append((v, f"failed ({d.get('error')})", None, None, None))
    elif prog.is_file():
        d = json.loads(prog.read_text())
        rows.append((v, d.get("status", "running"), d.get("epoch"), d.get("step"), d.get("train_masked_mse")))
    else:
        rows.append((v, "not_started", 0, 0, None))
print(json.dumps({"run_root": str(root), "variants": [
    {"variant": v, "status": s, "epoch": ep, "step": st, "metric": m}
    for v, s, ep, st, m in rows
]}, indent=2))
PY
fi

if [[ "$1" == "--check-only" ]]; then
    shift
    target_variants=("fixed" "camera_head" "camera_token")
    if [[ $# -ge 1 && ( "$1" == "fixed" || "$1" == "camera_head" || "$1" == "camera_token" ) ]]; then
        target_variants=("$1")
        shift
    fi
    for v in "${target_variants[@]}"; do
        "$PYTHON_BIN" -u "${PKG_DIR}/training/train_imagenet_camera_ddp.py" \
            --check-only \
            --variant "$v" \
            --data-root "$DATA_ROOT" \
            --index-cache "$INDEX_CACHE" \
            --outdir "${RUN_ROOT}/${v}_vitb_mask75_sf1_b4096_seed${SEED}" \
            --epochs "$EPOCHS" \
            --warmup-epochs "$WARMUP_EPOCHS" \
            --per-gpu-batch-size "$PER_GPU_BATCH" \
            --grad-accum-steps "$GRAD_ACCUM" \
            --expected-world-size "${GMAE_EXPECTED_WORLD_SIZE:-16}" \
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

VARIANT="$1"
if [[ "$VARIANT" != "fixed" && "$VARIANT" != "camera_head" && "$VARIANT" != "camera_token" ]]; then
    usage
    exit 2
fi
shift

# Auto-detect 2x8 topology from Volcengine MLP / PET / SLURM / hostname / shared-FS rendezvous.
NNODES="${NNODES:-${MLP_WORKER_NUM:-${PET_NNODES:-${SLURM_NNODES:-2}}}}"
NODE_RANK="${NODE_RANK:-${MLP_ROLE_INDEX:-${MLP_TASK_INDEX:-${PET_NODE_RANK:-${VK_TASK_INDEX:-${SLURM_NODEID:-}}}}}}"
NPROC_PER_NODE="${NPROC_PER_NODE:-${MLP_WORKER_GPU:-${PET_NPROC_PER_NODE:-8}}}"

RAW_PORT="${MASTER_PORT:-${MLP_WORKER_0_PORT:-${PET_MASTER_PORT:-29500}}}"
MASTER_PORT="${RAW_PORT%%,*}"
MASTER_ADDR="${MASTER_ADDR:-${MLP_WORKER_0_HOST:-${PET_MASTER_ADDR:-}}}"

if [[ -z "$NODE_RANK" ]]; then
    host_str="$(hostname)"
    if [[ "$host_str" =~ -([0-9]+)$ ]]; then
        NODE_RANK="${BASH_REMATCH[1]}"
    fi
fi

if [[ "$NNODES" == "1" ]]; then
    NODE_RANK="${NODE_RANK:-0}"
    MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
fi

EXPECTED_WORLD_SIZE="${GMAE_EXPECTED_WORLD_SIZE:-$(( NNODES * NPROC_PER_NODE ))}"
EXPECTED_EFF_BATCH="${GMAE_EXPECTED_EFF_BATCH:-4096}"
OUTDIR="${GMAE_RUN_DIR:-${RUN_ROOT}/${VARIANT}_vitb_mask75_sf1_b${EXPECTED_EFF_BATCH}_seed${SEED}}"
mkdir -p "$OUTDIR"

# Shared-filesystem fallback if custom multi-replica container omits MLP_WORKER_0_HOST.
if [[ -z "$MASTER_ADDR" && -n "$NODE_RANK" && "$NNODES" -gt 1 ]]; then
    rdzv_tag="${MLP_TASK_ID:-${HOSTNAME%-*}}"
    rdzv_file="${OUTDIR}/.rdzv_master_${rdzv_tag}.addr"
    if [[ "$NODE_RANK" == "0" ]]; then
        MASTER_ADDR="$(hostname -i | awk '{print $1}')"
        printf '%s\n' "$MASTER_ADDR" > "${rdzv_file}.tmp.$$"
        mv -f "${rdzv_file}.tmp.$$" "$rdzv_file"
    else
        for _ in $(seq 1 120); do
            if [[ -s "$rdzv_file" ]]; then
                MASTER_ADDR="$(head -n 1 "$rdzv_file" | tr -d '[:space:]')"
                [[ -n "$MASTER_ADDR" ]] && break
            fi
            sleep 1
        done
    fi
fi

if [[ -z "$NODE_RANK" || -z "$MASTER_ADDR" ]]; then
    echo "ERROR: Multi-node launch requires NODE_RANK and MASTER_ADDR." >&2
    exit 2
fi

echo "[launch_2x8] variant=${VARIANT} host=$(hostname) node_rank=${NODE_RANK}/${NNODES} nproc=${NPROC_PER_NODE} master=${MASTER_ADDR}:${MASTER_PORT} outdir=${OUTDIR}"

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
export TORCH_EXTENSIONS_DIR="${REPO_DIR}/.cache/torch_extensions_node_${NODE_RANK}"
export TMPDIR="${GMAE_TMPDIR:-${REPO_DIR}/.cache/tmp_node_${NODE_RANK}}"
mkdir -p "$OUTDIR" "$(dirname -- "$INDEX_CACHE")" "$TORCH_HOME" "$TORCH_EXTENSIONS_DIR" "$TMPDIR"

exec "$TORCHRUN_BIN" \
    --nnodes="$NNODES" \
    --node_rank="$NODE_RANK" \
    --nproc_per_node="$NPROC_PER_NODE" \
    --master_addr="$MASTER_ADDR" \
    --master_port="$MASTER_PORT" \
    "${PKG_DIR}/training/train_imagenet_camera_ddp.py" \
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
