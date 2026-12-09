#!/usr/bin/env bash
# Isolated Paper-Exact v2 LeWorldModel-3D entrypoint (cam_symbreak presets remain available).
set -euo pipefail
PKG_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="${GMAE_REPO_DIR:-/personal_fast_storage/GMAE}"
PYTHON_BIN="${GMAE_PYTHON:-${REPO_DIR}/.venv/bin/python}"
TORCHRUN_BIN="${GMAE_TORCHRUN:-${REPO_DIR}/.venv/bin/torchrun}"
DATA_ROOT="${GMAE_DATA_ROOT:-/projects/xts0030/public/datasets/imagenet}"
RUN_ROOT="${GMAE_RUN_ROOT:-/projects/xts0030/public/cxx/gaussian_mae/runs/imagenet1k_vitb_pe2_lewm_3d_20261209}"
INDEX_CACHE="${GMAE_INDEX_CACHE:-/projects/xts0030/public/cxx/gaussian_mae/cache/imagenet1k_index_v1.json.gz}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${GMAE_THREADS:-4}" MKL_NUM_THREADS="${GMAE_THREADS:-4}" OPENBLAS_NUM_THREADS=1
usage() { echo "Usage: $0 [--check-only] [--preset] {lewm3d_s1_fix|lewm3d_s1_fix_detach_cam|baseline_v2|s1_dual_crop|s2_weak_sup|s3_canon_soft|s3_canon_hard|s13_dual_canon_soft} [fixed|camera_head|camera_token] [trainer flags]; $0 --status" >&2; }
if [[ "${1:-}" == --status ]]; then
    exec "$PYTHON_BIN" - "$RUN_ROOT" <<'PY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1]); rows=[]
for path in sorted(root.glob('*/*/progress.json')):
    d=json.loads(path.read_text()); rows.append(dict(run=str(path.parent),**d))
print(json.dumps(dict(run_root=str(root),runs=rows),indent=2))
PY
fi
CHECK=0
if [[ "${1:-}" == --check-only ]]; then CHECK=1; shift; fi
if [[ "${1:-}" == --preset ]]; then shift; fi
PRESET="${1:-}"
[[ -n "$PRESET" ]] || { usage; exit 2; }
shift
PRESET_ARGS=()
BATCH=128
case "$PRESET" in
    baseline_v2) ;;
    s1_dual_crop|s13_dual_canon_soft)
        BATCH=64
        PRESET_ARGS+=(--dual-crop --dual-crop-sampling nested --xview-loss-weight 0.5 --xview-warmup-epochs 10 --equiv-loss-weight 0.1 --cam-anchor-weight 1e-3 --batched-rasterize)
        [[ "$PRESET" != s13_dual_canon_soft ]] || PRESET_ARGS+=(--canonical-mode soft)
        ;;
    s2_weak_sup)
        # A real cache is required even in preflight; tests pass an explicitly marked mock cache.
        if [[ -n "${GMAE_CAM_SUP_CACHE:-}" ]]; then
            PRESET_ARGS+=(--cam-sup-cache "$GMAE_CAM_SUP_CACHE")
        else
            FOUND_CACHE=0
            for arg in "$@"; do [[ "$arg" != --cam-sup-cache && "$arg" != --cam-sup-cache=* ]] || FOUND_CACHE=1; done
            [[ "$FOUND_CACHE" == 1 ]] || { echo 's2_weak_sup requires --cam-sup-cache PATH or GMAE_CAM_SUP_CACHE' >&2; exit 2; }
        fi
        PRESET_ARGS+=(--cam-sup-geom-mode ratio_wide_xy --cam-sup-weight 0.05 --cam-sup-focal-weight 1 --cam-sup-shift-weight 0.5)
        ;;
    s3_canon_soft) PRESET_ARGS+=(--canonical-mode soft) ;;
    s3_canon_hard) PRESET_ARGS+=(--canonical-mode hard --canonical-hard-scale-mode independent_s0) ;;
    lewm3d_s1_fix|lewm3d_s1_fix_detach_cam)
        # PE2 LeWorldModel-3D: S1 dual crop fix + camera SIGReg (pos. 1) + latent SIGReg (pos. 3)
        # + camera-action predictor (pos. 4); the detach_cam variant adds position 5.
        BATCH=64
        PRESET_ARGS+=(--dual-crop --dual-crop-sampling nested --dual-crop-randaug photometric_shared
            --batched-rasterize --xview-detach-gaussians --xview-loss-weight 0.1 --xview-warmup-epochs 10
            --equiv-loss-weight 0.05 --cam-anchor-weight 0.0
            --cam-sigreg-weight 0.02 --cam-sigreg-focal-std 0.20 --cam-sigreg-shift-std 0.15 --cam-sigreg-slices 64
            --wm-feat-mode mean_cls --wm-dim 256 --wm-projector-hidden-dim 512 --wm-predictor-depth 2
            --wm-pred-weight 0.02 --wm-sigreg-weight 0.05 --wm-warmup-epochs 10 --wm-sigreg-slices 256)
        [[ "$PRESET" != lewm3d_s1_fix_detach_cam ]] || PRESET_ARGS+=(--cam-equiv-detach-encoder)
        ;;
    *) usage; exit 2 ;;
esac
if [[ "$PRESET" != baseline_v2 ]]; then
    PRESET_ARGS+=(--camera-shift-mode principal_point --xy-bound 2.5 --camera-max-log-focal-delta 1.2 --camera-max-shift 1.5)
fi
VARIANTS=(fixed camera_head camera_token)
if [[ "${1:-}" =~ ^(fixed|camera_head|camera_token)$ ]]; then VARIANTS=("$1"); shift;
elif [[ "$CHECK" == 0 ]]; then usage; exit 2; fi
NNODES="${NNODES:-${MLP_WORKER_NUM:-${PET_NNODES:-1}}}"
NODE_RANK="${NODE_RANK:-${MLP_ROLE_INDEX:-${MLP_TASK_INDEX:-${PET_NODE_RANK:-0}}}}"
NPROC_PER_NODE="${NPROC_PER_NODE:-${MLP_WORKER_GPU:-${PET_NPROC_PER_NODE:-8}}}"
WORLD="${GMAE_EXPECTED_WORLD_SIZE:-$(( NNODES * NPROC_PER_NODE ))}"
BATCH="${GMAE_PER_GPU_BATCH:-$BATCH}"
ACCUM="${GMAE_GRAD_ACCUM:-$((4096 / WORLD / BATCH))}"
EFF="${GMAE_EXPECTED_EFF_BATCH:-4096}"
SEED="${GMAE_SEED:-44}"
BASE=(--data-root "$DATA_ROOT" --index-cache "$INDEX_CACHE"
    --epochs "${GMAE_EPOCHS:-400}" --warmup-epochs "${GMAE_WARMUP_EPOCHS:-20}"
    --per-gpu-batch-size "$BATCH" --grad-accum-steps "$ACCUM" --expected-world-size "$WORLD" --expected-effective-batch-size "$EFF"
    --lr "${GMAE_LR:-1e-4}" --lr-scaling "${GMAE_LR_SCALING:-mae256}" --camera-lr-scale "${GMAE_CAMERA_LR_SCALE:-0.1}"
    --weight-decay "${GMAE_WEIGHT_DECAY:-0.05}" --clip-grad-norm "${GMAE_CLIP_GRAD_NORM:-1.0}"
    --scale-factor "${GMAE_SCALE_FACTOR:-1.0}" --camera-model pinhole --camera-z "${GMAE_CAMERA_Z:-5}"
    --focal-length "${GMAE_FOCAL_LENGTH:-560}" --quat-activation sigmoid --normalize-encoder-input --randaugment
    --loss-target masked --precision "${GMAE_PRECISION:-bf16}" --workers "${GMAE_WORKERS:-8}" --threads "${GMAE_THREADS:-4}"
    --seed "$SEED" --val-seed "${GMAE_VAL_SEED:-1044}" --val-samples "${GMAE_VAL_SAMPLES:-4096}")
if [[ "$CHECK" == 1 ]]; then
    for VARIANT in "${VARIANTS[@]}"; do
        "$PYTHON_BIN" -u "${PKG_DIR}/training/train_cam_symbreak_ddp.py" --check-only --variant "$VARIANT" \
            --outdir "${RUN_ROOT}/${PRESET}/${VARIANT}_seed${SEED}" "${BASE[@]}" "${PRESET_ARGS[@]}" "$@"
    done
    exit 0
fi
VARIANT="${VARIANTS[0]}"
OUTDIR="${GMAE_RUN_DIR:-${RUN_ROOT}/${PRESET}/${VARIANT}_seed${SEED}}"
test -x "$PYTHON_BIN"
test -x "$TORCHRUN_BIN"
test -d "$DATA_ROOT/train"
test -d "$DATA_ROOT/val"
export TORCH_HOME="${REPO_DIR}/.cache/torch"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-${REPO_DIR}/.cache/torch_extensions_cam_symbreak_${PRESET}_${VARIANT}_node${NODE_RANK}}"
# Keep TMPDIR short and container-local so DataLoader multiprocessing AF_UNIX sockets stay well under Linux's 108-byte UNIX_PATH_MAX.
export TMPDIR="${GMAE_TMPDIR:-/tmp/gmae_cs_n${NODE_RANK}}"
mkdir -p "$OUTDIR" "$TORCH_EXTENSIONS_DIR" "$TMPDIR"
RAW_PORT="${MASTER_PORT:-${MLP_WORKER_0_PORT:-${PET_MASTER_PORT:-29530}}}"
if [[ "$NNODES" == 1 ]]; then
    DIST_ARGS=(--standalone --nnodes=1 --nproc_per_node="$NPROC_PER_NODE")
else
    DIST_ARGS=(--nnodes="$NNODES" --node_rank="$NODE_RANK" --nproc_per_node="$NPROC_PER_NODE"
               --master_addr="${MASTER_ADDR:-${MLP_WORKER_0_HOST:-${PET_MASTER_ADDR:-127.0.0.1}}}" --master_port="${RAW_PORT%%,*}")
fi
echo "[pe2_lewm_3d] preset=$PRESET variant=$VARIANT world=$WORLD physical_batch=$BATCH accum=$ACCUM outdir=$OUTDIR"
exec "$TORCHRUN_BIN" "${DIST_ARGS[@]}" "${PKG_DIR}/training/train_cam_symbreak_ddp.py" \
    --variant "$VARIANT" --outdir "$OUTDIR" "${BASE[@]}" "${PRESET_ARGS[@]}" --auto-resume "$@"
