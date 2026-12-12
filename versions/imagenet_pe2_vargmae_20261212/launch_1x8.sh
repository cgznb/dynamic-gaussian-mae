#!/usr/bin/env bash
set -euo pipefail
PKG_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="${GMAE_REPO_DIR:-/personal_fast_storage/GMAE}"
PYTHON_BIN="${GMAE_PYTHON:-${REPO_DIR}/.venv/bin/python}"
TORCHRUN_BIN="${GMAE_TORCHRUN:-${REPO_DIR}/.venv/bin/torchrun}"
DATA_ROOT="${GMAE_DATA_ROOT:-/projects/xts0030/public/datasets/imagenet}"
INDEX_CACHE="${GMAE_INDEX_CACHE:-/projects/xts0030/public/cxx/gaussian_mae/cache/imagenet1k_index_v1.json.gz}"
RUN_ROOT="${GMAE_RUN_ROOT:-/projects/xts0030/public/cxx/gaussian_mae/runs/imagenet1k_pe2_vargmae_20261212}"
TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-${REPO_DIR}/.cache/torch_ext_vargmae_20261212}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export TORCH_EXTENSIONS_DIR
export OMP_NUM_THREADS="${GMAE_THREADS:-4}" MKL_NUM_THREADS="${GMAE_THREADS:-4}" OPENBLAS_NUM_THREADS=1
cd "$PKG_DIR"

usage() {
  echo "Usage: $0 [--check-only] {A1|A2|A3} [trainer flags]" >&2
}
if [[ "${1:-}" == "--status" ]]; then
  exec "$PYTHON_BIN" - "$RUN_ROOT" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
rows = []
for path in sorted(root.glob("*/events.jsonl")):
    rows.append({"run": str(path.parent), "events": [json.loads(line) for line in path.read_text().splitlines()[-3:] if line.strip()]})
print(json.dumps({"run_root": str(root), "runs": rows}, indent=2))
PY
fi
CHECK_ONLY=0
if [[ "${1:-}" == "--check-only" ]]; then CHECK_ONLY=1; shift; fi
EXPERIMENT="${1:-}"
if [[ "$EXPERIMENT" != "A1" && "$EXPERIMENT" != "A2" && "$EXPERIMENT" != "A3" ]]; then usage; exit 2; fi
shift
OUTDIR="${GMAE_OUTDIR:-${RUN_ROOT}/${EXPERIMENT}}"
COMMON=(
  --experiment "$EXPERIMENT"
  --data-root "$DATA_ROOT"
  --index-cache "$INDEX_CACHE"
  --outdir "$OUTDIR"
  --epochs "${GMAE_EPOCHS:-100}"
  --per-gpu-batch-size "${GMAE_PER_GPU_BATCH:-16}"
  --grad-accum-steps "${GMAE_GRAD_ACCUM:-1}"
  --lr "${GMAE_LR:-1e-4}"
  --warmup-epochs "${GMAE_WARMUP_EPOCHS:-10}"
  --num-workers "${GMAE_NUM_WORKERS:-4}"
  --precision "${GMAE_PRECISION:-bf16}"
  --focal-length 560.0
  --camera-z 5.0
)
if [[ "$CHECK_ONLY" == 1 ]]; then
  exec "$PYTHON_BIN" -m training.train_vargmae_ddp "${COMMON[@]}" --smoke-steps 0 --max-train-samples "${GMAE_CHECK_SAMPLES:-64}" "$@" --help >/dev/null
fi
NNODES="${NNODES:-1}"
NPROC_PER_NODE="${NPROC_PER_NODE:-${MLP_WORKER_GPU:-8}}"
if [[ "$NNODES" == 1 && "$NPROC_PER_NODE" == 1 ]]; then
  exec "$PYTHON_BIN" -m training.train_vargmae_ddp "${COMMON[@]}" "$@"
fi
exec "$TORCHRUN_BIN" --nnodes "$NNODES" --nproc_per_node "$NPROC_PER_NODE" \
  training/train_vargmae_ddp.py "${COMMON[@]}" "$@"
