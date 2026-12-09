#!/usr/bin/env bash
# Unified 1x2 A100 low_priority downstream evaluation continuation for completed 400-epoch models:
#   - pe2_fixed_400ep
#   - pe2_head_400ep
#   - s13_head_400ep (already completed; auto-skipped)
#
# Runs remaining 90-epoch Online Linear Probe models sequentially on GPUs 0,1
# (world=2, bs=512, accum=4 -> exact eff_batch=4096, GlobalBN=4096).
# Fully idempotent & preemption-resumable via per-model completion receipts and --auto-resume.
set -euo pipefail

REPO_DIR="/personal_fast_storage/GMAE"
PYTHON_BIN="${REPO_DIR}/.venv/bin/python"
TORCHRUN_BIN="${REPO_DIR}/.venv/bin/torchrun"
EVAL_ROOT="/projects/xts0030/public/cxx/gaussian_mae/evals/imagenet_pe2_s13_400ep_downstream_20261207"
RUNTIME_REF="/projects/xts0030/public/cxx/gaussian_mae/evals/imagenet_stopped7_downstream_20261205/runtime"
MANIFEST="${EVAL_ROOT}/manifest.json"
RESULTS_ROOT="${EVAL_ROOT}/results"
LOG_DIR="${EVAL_ROOT}/logs"

mkdir -p "$RESULTS_ROOT" "$LOG_DIR"

export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export TORCH_HOME="${REPO_DIR}/.cache/torch"
export TORCH_EXTENSIONS_DIR="${REPO_DIR}/.cache/torch_extensions_pe2_s13_eval"
export MPLCONFIGDIR="/tmp/gmae_pe2_s13_mpl"
export GMAE_BSDS_VENDOR="${RUNTIME_REF}/py-bsds500"
export LD_LIBRARY_PATH="${RUNTIME_REF}/cpp_compat/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export PYTHONPATH="${EVAL_ROOT}/source:${RUNTIME_REF}/python_deps${PYTHONPATH:+:${PYTHONPATH}}"
mkdir -p "$TORCH_EXTENSIONS_DIR" "$MPLCONFIGDIR"

PREEMPTED=0
CURRENT_PID=""
on_signal() {
    local sig=$1
    local code=$2
    PREEMPTED=1
    echo "[PE2+S13 1x2 Eval] Received ${sig}; forwarding SIGTERM to child processes and exiting cleanly (${code})." >&2
    if [[ -n "$CURRENT_PID" ]]; then
        kill -TERM "$CURRENT_PID" 2>/dev/null || true
    fi
    pkill -TERM -P $$ 2>/dev/null || true
    wait 2>/dev/null || true
    exit "$code"
}
trap 'on_signal SIGTERM 143' TERM
trap 'on_signal SIGINT 130' INT

on_err() {
    local rc=$?
    local line=$1
    if [[ "$PREEMPTED" -eq 1 || "$rc" -eq 143 || "$rc" -eq 137 || "$rc" -eq 130 ]]; then
        echo "[PE2+S13 1x2 Eval] Interrupted by preemption signal (rc=$rc at line $line); leaving clean resume state." >&2
        exit "$rc"
    fi
    "$PYTHON_BIN" - "${EVAL_ROOT}/failure.json" "$rc" "$line" <<'PY' || true
import json, sys, datetime
from pathlib import Path
Path(sys.argv[1]).write_text(json.dumps({
    "status": "failed",
    "exit_code": int(sys.argv[2]),
    "line": int(sys.argv[3]),
    "failed_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
}, indent=2) + "\n")
PY
    exit "$rc"
}
trap 'on_err $LINENO' ERR

echo "================================================================"
echo "[PE2+S13 400ep Downstream 1x2] Start $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "  MANIFEST:     $MANIFEST"
echo "  RESULTS_ROOT: $RESULTS_ROOT"
echo "================================================================"

MODELS=("pe2_fixed_400ep" "pe2_head_400ep" "s13_head_400ep")

# Stage 1 guard (all 3 already completed; run on cuda:0 if any missing)
for mid in "${MODELS[@]}"; do
    done_file="${RESULTS_ROOT}/${mid}/evaluation/cached_probe/completion.json"
    if [[ -f "$done_file" ]]; then
        echo "[Stage 1] ${mid} already completed; skipping."
        continue
    fi
    echo "[Stage 1] Running ${mid} evaluation suite on cuda:0..."
    (
        export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
        export TMPDIR="/tmp/gmae_s1_${mid}"
        mkdir -p "$TMPDIR"
        exec "$PYTHON_BIN" -u -m evaluation.run_suite \
            --manifest "$MANIFEST" \
            --model-id "$mid" \
            --output-root "$RESULTS_ROOT" \
            --stages "layer1,layer2,layer3" \
            --device "cuda:0" \
            --bsds-vendor "$GMAE_BSDS_VENDOR" \
            --workers 4 \
            --bsds-workers 4 \
            --threads 4
    ) >> "${LOG_DIR}/stage1_${mid}.log" 2>&1
    echo "[Stage 1] COMPLETED: ${mid}"
done

# Stage 2: Sequential 2-GPU 90-epoch Online Linear Probe on GPUs 0,1
# Preserves exact world=2, bs=512, accum=4 -> eff_batch=4096, GlobalBN=4096
LP_PORTS=(29611 29612 29613)
for idx in 0 1 2; do
    mid="${MODELS[$idx]}"
    done_file="${RESULTS_ROOT}/${mid}/online_linear_probe_90ep/completion.json"
    if [[ -f "$done_file" ]]; then
        echo "[Stage 2] ${mid} online 90ep LP already completed; skipping."
        continue
    fi
    port="${LP_PORTS[$idx]}"
    echo "[Stage 2] Running ${mid} 90ep Online LP on GPUs=0,1 (world=2, bs=512, accum=4, port=${port})..."
    (
        export CUDA_VISIBLE_DEVICES="0,1"
        export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
        export TMPDIR="/tmp/gmae_lp_${mid}"
        mkdir -p "$TMPDIR"
        exec "$TORCHRUN_BIN" \
            --standalone --nnodes=1 --nproc_per_node=2 \
            --master_addr=127.0.0.1 --master_port="$port" \
            -m linprobe.train_imagenet_linear_probe_ddp \
            --manifest "$MANIFEST" \
            --model-id "$mid" \
            --output-root "$RESULTS_ROOT" \
            --epochs 90 \
            --warmup-epochs 10 \
            --batch-size 512 \
            --feature-accumulation-steps 4 \
            --val-batch-size 512 \
            --expected-world-size 2 \
            --expected-effective-batch-size 4096 \
            --precision bf16 \
            --workers 6 \
            --threads 2 \
            --seed 44 \
            --auto-resume
    ) >> "${LOG_DIR}/stage2_lp_${mid}.log" 2>&1 &
    CURRENT_PID=$!
    wait "$CURRENT_PID"
    CURRENT_PID=""
    echo "[Stage 2] COMPLETED: ${mid}"
done

"$PYTHON_BIN" - "${EVAL_ROOT}/completion.json" "$RESULTS_ROOT" <<'PY'
import json, sys, datetime
from pathlib import Path
res = Path(sys.argv[2])
models = ["pe2_fixed_400ep", "pe2_head_400ep", "s13_head_400ep"]
for m in models:
    assert (res / m / "evaluation" / "cached_probe" / "completion.json").is_file(), f"Missing eval completion for {m}"
    assert (res / m / "online_linear_probe_90ep" / "completion.json").is_file(), f"Missing LP completion for {m}"
Path(sys.argv[1]).write_text(json.dumps({
    "status": "completed",
    "completed_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "models": models,
    "results_root": str(res),
}, indent=2) + "\n")
PY
echo "[PE2+S13 400ep Downstream 1x2] ALL 3 MODELS COMPLETED at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
