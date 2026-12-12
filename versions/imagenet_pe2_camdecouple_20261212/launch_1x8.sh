#!/usr/bin/env bash
# CamDecouple-GMAE, one node. --check-only never starts torchrun.
set -euo pipefail
PKG_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="${GMAE_REPO_DIR:-/personal_fast_storage/GMAE}"
PYTHON_BIN="${GMAE_PYTHON:-${REPO_DIR}/.venv/bin/python}"
TORCHRUN_BIN="${GMAE_TORCHRUN:-${REPO_DIR}/.venv/bin/torchrun}"
TRAINER="${PKG_DIR}/training/train_cam_decouple_ddp.py"
DATA_ROOT="${GMAE_DATA_ROOT:-/projects/xts0030/public/datasets/imagenet}"
RUN_ROOT="${GMAE_RUN_ROOT:-/projects/xts0030/public/cxx/gaussian_mae/runs/imagenet1k_vitb_pe2_camdecouple_20261212}"
INDEX_CACHE="${GMAE_INDEX_CACHE:-/projects/xts0030/public/cxx/gaussian_mae/cache/imagenet1k_index_v1.json.gz}"
export TMPDIR="${GMAE_TMPDIR:-/tmp/gmae_cd_n0}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${GMAE_THREADS:-4}" MKL_NUM_THREADS="${GMAE_THREADS:-4}" OPENBLAS_NUM_THREADS=1
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-${REPO_DIR}/.cache/torch_ext_camdecouple_20261212}"

usage() {
    printf 'Usage: %s [--check-only] [--preset] {B1|B2} [trainer options]\n' "$0"
    printf 'B1: gamma=0, plain decoder. B2: gamma=0.05, AdaLN, rays, scheduled sampling, SoftCanon.\n'
}

CHECK=0
RESUME=(--auto-resume)
SEED="${GMAE_SEED:-44}"
PRESET=''
EXTRA=()
while (($#)); do
    case "$1" in
        --check-only) CHECK=1 ;;
        --check-data) CHECK=1; EXTRA+=(--check-data) ;;
        --help|-h) usage; exec "$PYTHON_BIN" "$TRAINER" --help ;;
        --seed) [[ $# -ge 2 ]] || { usage >&2; exit 2; }; shift; SEED="$1" ;;
        --seed=*) SEED="${1#*=}" ;;
        --preset|--variant)
            [[ $# -ge 2 && -z "$PRESET" ]] || { usage >&2; exit 2; }
            shift
            PRESET="${1^^}" ;;
        --preset=*|--variant=*)
            [[ -z "$PRESET" ]] || { usage >&2; exit 2; }
            PRESET="${1#*=}"
            PRESET="${PRESET^^}" ;;
        B1|B2|b1|b2)
            [[ -z "$PRESET" ]] || { usage >&2; exit 2; }
            PRESET="${1^^}" ;;
        --resume|--resume=*) RESUME=(); EXTRA+=("$1") ;;
        *) EXTRA+=("$1") ;;
    esac
    shift
done
[[ "$PRESET" == B1 || "$PRESET" == B2 ]] || { usage >&2; exit 2; }

WORLD="${NPROC_PER_NODE:-8}"
BATCH="${GMAE_PER_GPU_BATCH:-64}"
EFF="${GMAE_EXPECTED_EFF_BATCH:-4096}"
ACCUM="${GMAE_GRAD_ACCUM:-$((EFF / WORLD / BATCH))}"
OUTDIR="${GMAE_RUN_DIR:-${RUN_ROOT}/${PRESET}/seed${SEED}}"
BASE=(--preset "$PRESET" --outdir "$OUTDIR" --data-root "$DATA_ROOT"
    --index-cache "$INDEX_CACHE"
    --epochs "${GMAE_EPOCHS:-400}" --warmup-epochs "${GMAE_WARMUP_EPOCHS:-20}"
    --per-gpu-batch-size "$BATCH" --grad-accum-steps "$ACCUM"
    --expected-world-size "$WORLD" --expected-effective-batch-size "$EFF"
    --lr "${GMAE_LR:-1e-4}" --lr-scaling "${GMAE_LR_SCALING:-mae256}"
    --camera-lr-scale "${GMAE_CAMERA_LR_SCALE:-0.1}" --weight-decay "${GMAE_WEIGHT_DECAY:-0.05}"
    --clip-grad-norm "${GMAE_CLIP_GRAD_NORM:-1.0}" --scale-factor "${GMAE_SCALE_FACTOR:-1.0}"
    --camera-z "${GMAE_CAMERA_Z:-5}" --focal-length "${GMAE_FOCAL_LENGTH:-560}"
    --precision "${GMAE_PRECISION:-bf16}" --workers "${GMAE_WORKERS:-8}" --threads "$OMP_NUM_THREADS"
    --seed "$SEED" --val-seed "${GMAE_VAL_SEED:-1044}" --val-samples "${GMAE_VAL_SAMPLES:-4096}")
if ((CHECK)); then
    exec "$PYTHON_BIN" -u "$TRAINER" --check-only "${BASE[@]}" "${EXTRA[@]}"
fi

# One ephemeral rendezvous per launch avoids a shared fixed TCP port.
mkdir -p "$TMPDIR"
echo "[camdecouple] preset=$PRESET world=$WORLD physical_batch=$BATCH accum=$ACCUM outdir=$OUTDIR"
exec "$TORCHRUN_BIN" --standalone --nnodes=1 --nproc_per_node="$WORLD" "$TRAINER" \
    "${BASE[@]}" "${RESUME[@]}" "${EXTRA[@]}"
