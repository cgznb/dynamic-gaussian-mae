#!/usr/bin/env bash
# Unified 1x8 A100 low_priority downstream evaluation for 3 completed 400-epoch models:
#   - pe2_fixed_400ep
#   - pe2_head_400ep
#   - s13_head_400ep
#
# Stage 1 (3-way parallel on GPUs 0,1,2): Recon50K, Camera counterfactual, VOC, BSDS, Features, kNN, Cached LP
# Stage 2 (3-way parallel across all 8 GPUs: 2 + 2 + 4): 90-epoch Online Linear Probe (exact eff_batch=4096, GlobalBN=4096)
# Fully idempotent & preemption-resumable via per-stage completion receipts and --auto-resume.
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
on_signal() {
    local sig=$1
    local code=$2
    PREEMPTED=1
    echo "[PE2+S13 Eval] Received ${sig}; forwarding SIGTERM to child processes and exiting cleanly (${code})." >&2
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
        echo "[PE2+S13 Eval] Interrupted by preemption signal (rc=$rc at line $line); leaving clean resume state." >&2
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
echo "[PE2+S13 400ep Downstream] Start $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "  MANIFEST:     $MANIFEST"
echo "  RESULTS_ROOT: $RESULTS_ROOT"
echo "================================================================"

# ------------------------------------------------------------------
# Stage 1: 3-way parallel evaluation suites (Recon/Camera/VOC/BSDS/Features/kNN/CachedLP)
# ------------------------------------------------------------------
MODELS=("pe2_fixed_400ep" "pe2_head_400ep" "s13_head_400ep")
STAGE1_PIDS=()
STAGE1_NAMES=()

for idx in 0 1 2; do
    mid="${MODELS[$idx]}"
    done_file="${RESULTS_ROOT}/${mid}/evaluation/cached_probe/completion.json"
    if [[ -f "$done_file" ]]; then
        echo "[Stage 1] ${mid} already completed; skipping."
        continue
    fi
    echo "[Stage 1] Launching ${mid} evaluation suite on cuda:${idx}..."
    (
        export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
        export TMPDIR="/tmp/gmae_s1_${mid}"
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
    STAGE1_PIDS+=($!)
    STAGE1_NAMES+=("$mid")
done

if [[ "${#STAGE1_PIDS[@]}" -gt 0 ]]; then
    FAIL=0
    for i in "${!STAGE1_PIDS[@]}"; do
        if ! wait "${STAGE1_PIDS[$i]}"; then
            echo "[Stage 1] FAILED: ${STAGE1_NAMES[$i]} (tail of log):" >&2
            tail -n 30 "${LOG_DIR}/stage1_${STAGE1_NAMES[$i]}.log" >&2 || true
            FAIL=1
        else
            echo "[Stage 1] COMPLETED: ${STAGE1_NAMES[$i]}"
        fi
    done
    [[ "$FAIL" -eq 0 ]] || exit 1
fi
echo "[Stage 1] All 3 models' inference/VOC/BSDS/kNN/CachedLP stages complete!"

# ------------------------------------------------------------------
# Stage 2: 3-way PARALLEL 90-epoch Online Linear Probe across all 8 GPUs (2 + 2 + 4)
#   pe2_fixed_400ep -> GPU 0,1   (world=2, bs=512, accum=4 -> eff_batch=4096, GlobalBN=4096)
#   pe2_head_400ep  -> GPU 2,3   (world=2, bs=512, accum=4 -> eff_batch=4096, GlobalBN=4096)
#   s13_head_400ep  -> GPU 4,5,6,7 (world=4, bs=512, accum=2 -> eff_batch=4096, GlobalBN=4096)
# ------------------------------------------------------------------
LP_GPUS=("0,1" "2,3" "4,5,6,7")
LP_WORLD=(2 2 4)
LP_ACCUM=(4 4 2)
LP_PORTS=(29611 29612 29613)
LP_PIDS=()
LP_NAMES=()

for idx in 0 1 2; do
    mid="${MODELS[$idx]}"
    done_file="${RESULTS_ROOT}/${mid}/online_linear_probe_90ep/completion.json"
    if [[ -f "$done_file" ]]; then
        echo "[Stage 2] ${mid} online 90ep LP already completed; skipping."
        continue
    fi
    gpus="${LP_GPUS[$idx]}"
    world="${LP_WORLD[$idx]}"
    accum="${LP_ACCUM[$idx]}"
    port="${LP_PORTS[$idx]}"
    echo "[Stage 2] Launching ${mid} 90ep Online LP in parallel on GPUs=${gpus} (world=${world}, bs=512, accum=${accum}, port=${port})..."
    (
        export CUDA_VISIBLE_DEVICES="$gpus"
        export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
        export TMPDIR="/tmp/gmae_lp_${mid}"
        mkdir -p "$TMPDIR"
        exec "$TORCHRUN_BIN" \
            --standalone --nnodes=1 --nproc_per_node="$world" \
            --master_addr=127.0.0.1 --master_port="$port" \
            -m linprobe.train_imagenet_linear_probe_ddp \
            --manifest "$MANIFEST" \
            --model-id "$mid" \
            --output-root "$RESULTS_ROOT" \
            --epochs 90 \
            --warmup-epochs 10 \
            --batch-size 512 \
            --feature-accumulation-steps "$accum" \
            --val-batch-size 512 \
            --expected-world-size "$world" \
            --expected-effective-batch-size 4096 \
            --precision bf16 \
            --workers 6 \
            --threads 2 \
            --seed 44 \
            --auto-resume
    ) > "${LOG_DIR}/stage2_lp_${mid}.log" 2>&1 &
    LP_PIDS+=($!)
    LP_NAMES+=("$mid")
done

if [[ "${#LP_PIDS[@]}" -gt 0 ]]; then
    FAIL=0
    for i in "${!LP_PIDS[@]}"; do
        if ! wait "${LP_PIDS[$i]}"; then
            echo "[Stage 2] FAILED: ${LP_NAMES[$i]} (tail of log):" >&2
            tail -n 30 "${LOG_DIR}/stage2_lp_${LP_NAMES[$i]}.log" >&2 || true
            FAIL=1
        else
            echo "[Stage 2] COMPLETED: ${LP_NAMES[$i]}"
        fi
    done
    [[ "$FAIL" -eq 0 ]] || exit 1
fi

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
echo "[PE2+S13 400ep Downstream] ALL 3 MODELS COMPLETED at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
