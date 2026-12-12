#!/usr/bin/env bash
# Local 1xA100 sequential evaluation runner for P0 batch:
#   1) lewm3d_s1fix_s3hard_head_100ep: layer3 FIRST (features, knn, cached_probe -> fast verdict in ~45m),
#      then layer1,layer2 (50K recon/rFID, camera CF, VOC, BSDS).
#   2) s1fix_fixed_100ep: layer3 (features, knn, cached_probe), then layer1,layer2 (50K recon/rFID, camera, VOC, BSDS).
# Refreshes summary_comparison.md / .json (including spectral effective rank) after every step.
set -euo pipefail

REPO_DIR="/personal_fast_storage/GMAE"
PYTHON_BIN="${REPO_DIR}/.venv/bin/python"
EVAL_ROOT="/projects/xts0030/public/cxx/gaussian_mae/evals/imagenet_p0_lewm3d_s3hard_and_s1fix_fixed_20261211"
RUNTIME_REF="/projects/xts0030/public/cxx/gaussian_mae/evals/imagenet_stopped7_downstream_20261205/runtime"
MANIFEST="${EVAL_ROOT}/manifest.json"
RESULTS_ROOT="${EVAL_ROOT}/results"
LOG_DIR="${EVAL_ROOT}/logs"
LOCK_FILE="${EVAL_ROOT}/.run_1gpu.lock"

# Format: model_id:stages:done_relpath
PLAN=(
  "lewm3d_s1fix_s3hard_head_100ep:layer3:cached_probe/completion.json"
  "lewm3d_s1fix_s3hard_head_100ep:layer1,layer2:bsds/completion.json"
  "s1fix_fixed_100ep:layer3:cached_probe/completion.json"
  "s1fix_fixed_100ep:layer1,layer2:bsds/completion.json"
)

MODE="run"
if [[ "${1:-}" == "--check-only" ]]; then
  MODE="check"
elif [[ "${1:-}" == "--status" ]]; then
  MODE="status"
fi

mkdir -p "$RESULTS_ROOT" "$LOG_DIR"

export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TORCH_HOME="${REPO_DIR}/.cache/torch"
export TORCH_EXTENSIONS_DIR="${REPO_DIR}/.cache/torch_extensions_p0_eval_20261211"
export MPLCONFIGDIR="/tmp/gmae_p0_eval_mpl"
export GMAE_BSDS_VENDOR="${RUNTIME_REF}/py-bsds500"
export LD_LIBRARY_PATH="${RUNTIME_REF}/cpp_compat/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export PYTHONPATH="${EVAL_ROOT}/source:${RUNTIME_REF}/python_deps${PYTHONPATH:+:${PYTHONPATH}}"
export OMP_NUM_THREADS=6
export MKL_NUM_THREADS=6
export OPENBLAS_NUM_THREADS=1
mkdir -p "$TORCH_EXTENSIONS_DIR" "$MPLCONFIGDIR"

if [[ "$MODE" == "status" ]]; then
  echo "=== STATUS ($EVAL_ROOT) ==="
  for item in "${PLAN[@]}"; do
    IFS=':' read -r mid stages done_rel <<< "$item"
    done_file="${RESULTS_ROOT}/${mid}/evaluation/${done_rel}"
    if [[ -f "$done_file" ]]; then
      echo "  [DONE]    ${mid} (${stages})"
    elif [[ -d "${RESULTS_ROOT}/${mid}/evaluation" ]]; then
      echo "  [PARTIAL] ${mid} (${stages}) -> $(ls "${RESULTS_ROOT}/${mid}/evaluation" | tr '\n' ' ')"
    else
      echo "  [PENDING] ${mid} (${stages})"
    fi
  done
  exit 0
fi

if [[ "$MODE" == "check" ]]; then
  "$PYTHON_BIN" - "$MANIFEST" <<'PY'
import json, sys, subprocess
from pathlib import Path
from evaluation.common import read_model_entry, verify_inputs

mpath = sys.argv[1]
data = json.loads(Path(mpath).read_text())
for m in data["models"]:
    entry = read_model_entry(mpath, m["id"])
    verify_inputs(entry)
    # Test ModelAdapter load on CPU in isolated subprocess (one training source per process)
    code = (
        "import sys; "
        "from evaluation.common import read_model_entry; "
        "from evaluation.adapter import ModelAdapter; "
        f"e = read_model_entry({mpath!r}, {m['id']!r}); "
        "a = ModelAdapter(e, 'cpu', verify=False); "
        "print('LOADED', e['id'], a.meta['checkpoint_epoch'], a.meta['parameters'], a.meta['canonical_mode'])"
    )
    out = subprocess.check_output([sys.executable, "-c", code], text=True).strip()
    print(f"[CHECK OK] {m['id']} (ep={m['checkpoint_epoch']}, sha={m['checkpoint_sha256'][:12]}) -> {out}")
PY
  echo "[CHECK-ONLY PASSED]"
  exit 0
fi

exec 9>"$LOCK_FILE"
flock -n 9 || { echo "[ERROR] Another instance is already running ($LOCK_FILE)" >&2; exit 1; }

echo "================================================================"
echo "[Local 1-GPU P0 Eval Suite] Start $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "  MANIFEST:     $MANIFEST"
echo "  RESULTS_ROOT: $RESULTS_ROOT"
echo "  GPU:          CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
echo "================================================================"

for item in "${PLAN[@]}"; do
  IFS=':' read -r mid stages done_rel <<< "$item"
  done_file="${RESULTS_ROOT}/${mid}/evaluation/${done_rel}"
  if [[ -f "$done_file" ]]; then
    echo "[SKIP] ${mid} (${stages}) already completed."
    continue
  fi
  echo "----------------------------------------------------------------"
  echo "[START] ${mid} (${stages}) at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  "$PYTHON_BIN" -u -m evaluation.run_suite \
    --manifest "$MANIFEST" \
    --model-id "$mid" \
    --output-root "$RESULTS_ROOT" \
    --stages "$stages" \
    --device "cuda:0" \
    --bsds-vendor "$GMAE_BSDS_VENDOR" \
    --workers 6 \
    --bsds-workers 6 \
    --threads 6 2>&1 | tee -a "${LOG_DIR}/${mid}.log"
  echo "[DONE] ${mid} (${stages}) at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  "$PYTHON_BIN" "${EVAL_ROOT}/analyze_results.py" || true
done

"$PYTHON_BIN" - "${EVAL_ROOT}/completion.json" "$RESULTS_ROOT" <<'PY'
import datetime, json, sys
from pathlib import Path
res = Path(sys.argv[2])
models = ["lewm3d_s1fix_s3hard_head_100ep", "s1fix_fixed_100ep"]
for m in models:
    for req in ("reconstruction/completion.json", "camera/completion.json", "voc/completion.json", "bsds/completion.json", "knn/completion.json", "cached_probe/completion.json"):
        assert (res / m / "evaluation" / req).is_file(), f"Missing {req} for {m}"
Path(sys.argv[1]).write_text(json.dumps({
    "status": "completed",
    "completed_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "models": models,
    "results_root": str(res),
}, indent=2) + "\n")
PY

echo "[ALL P0 MODELS COMPLETED] at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
