#!/usr/bin/env bash
# 1x4 A100 standard rapid Stage 1 frozen downstream checkup (4-way parallel across GPUs 0,1,2,3):
#   GPU 0: pe2_token_400ep     (400ep completed)
#   GPU 1: s1_fix_head_100ep   (100ep completed)
#   GPU 2: s3_hard_head_200ep  (200ep completed)
#   GPU 3: s2_weak_head_snap   (frozen snapshot of actively training s2_weak_head)
# Stages: layer1,layer2,layer3 = Recon50K, Camera CF, VOC, BSDS, Features, kNN, Cached LP (~35-45 min total).
set -euo pipefail

REPO_DIR="/personal_fast_storage/GMAE"
PYTHON_BIN="${REPO_DIR}/.venv/bin/python"
EVAL_ROOT="/projects/xts0030/public/cxx/gaussian_mae/evals/imagenet_stage1_checkup4_20261209"
RUNTIME_REF="/projects/xts0030/public/cxx/gaussian_mae/evals/imagenet_stopped7_downstream_20261205/runtime"
MANIFEST="${EVAL_ROOT}/manifest.json"
RESULTS_ROOT="${EVAL_ROOT}/results"
LOG_DIR="${EVAL_ROOT}/logs"

mkdir -p "$RESULTS_ROOT" "$LOG_DIR"

export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export TORCH_HOME="${REPO_DIR}/.cache/torch"
export TORCH_EXTENSIONS_DIR="${REPO_DIR}/.cache/torch_extensions_stage1_checkup4"
export MPLCONFIGDIR="/tmp/gmae_checkup4_mpl"
export GMAE_BSDS_VENDOR="${RUNTIME_REF}/py-bsds500"
export LD_LIBRARY_PATH="${RUNTIME_REF}/cpp_compat/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export PYTHONPATH="${EVAL_ROOT}/source:${RUNTIME_REF}/python_deps${PYTHONPATH:+:${PYTHONPATH}}"
mkdir -p "$TORCH_EXTENSIONS_DIR" "$MPLCONFIGDIR"

echo "================================================================"
echo "[Stage 1 Rapid Checkup 1x4] Start $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "  MANIFEST:     $MANIFEST"
echo "  RESULTS_ROOT: $RESULTS_ROOT"
echo "================================================================"

MODELS=("pe2_token_400ep" "s1_fix_head_100ep" "s3_hard_head_200ep" "s2_weak_head_snap")
PIDS=()
NAMES=()

for idx in 0 1 2 3; do
    mid="${MODELS[$idx]}"
    done_file="${RESULTS_ROOT}/${mid}/evaluation/cached_probe/completion.json"
    if [[ -f "$done_file" ]]; then
        echo "[Checkup] ${mid} already completed; skipping."
        continue
    fi
    echo "[Checkup] Launching ${mid} Stage 1 suite on cuda:${idx}..."
    (
        export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
        export TMPDIR="/tmp/gmae_chk4_${mid}"
        mkdir -p "$TMPDIR"
        exec "$PYTHON_BIN" -u -m evaluation.run_suite \
            --manifest "$MANIFEST" \
            --model-id "$mid" \
            --output-root "$RESULTS_ROOT" \
            --stages "layer1,layer2,layer3" \
            --device "cuda:${idx}" \
            --bsds-vendor "$GMAE_BSDS_VENDOR" \
            --workers 4 \
            --bsds-workers 4 \
            --threads 4
    ) > "${LOG_DIR}/stage1_${mid}.log" 2>&1 &
    PIDS+=($!)
    NAMES+=("$mid")
done

if [[ "${#PIDS[@]}" -gt 0 ]]; then
    FAIL=0
    for i in "${!PIDS[@]}"; do
        if ! wait "${PIDS[$i]}"; then
            echo "[Checkup] FAILED: ${NAMES[$i]} (tail of log):" >&2
            tail -n 30 "${LOG_DIR}/stage1_${NAMES[$i]}.log" >&2 || true
            FAIL=1
        else
            echo "[Checkup] COMPLETED: ${NAMES[$i]}"
        fi
    done
    [[ "$FAIL" -eq 0 ]] || exit 1
fi

"$PYTHON_BIN" - "${EVAL_ROOT}/completion.json" "$RESULTS_ROOT" <<'PY'
import json, sys, datetime
from pathlib import Path
res = Path(sys.argv[2])
models = ["pe2_token_400ep", "s1_fix_head_100ep", "s3_hard_head_200ep", "s2_weak_head_snap"]
for m in models:
    assert (res / m / "evaluation" / "cached_probe" / "completion.json").is_file(), f"Missing eval completion for {m}"
Path(sys.argv[1]).write_text(json.dumps({
    "status": "completed",
    "completed_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "models": models,
    "results_root": str(res),
}, indent=2) + "\n")
PY
echo "[Stage 1 Rapid Checkup 1x4] ALL 4 MODELS COMPLETED at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
