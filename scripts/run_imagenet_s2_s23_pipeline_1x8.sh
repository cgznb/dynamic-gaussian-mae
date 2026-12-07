#!/usr/bin/env bash
# End-to-end, preemption-resumable 1x8 A100 low_priority pipeline for:
#   Stage 1: Offline GeoCalib (64 resumable shards) + Hybrid EXIF+GeoCalib cache
#   Stage 2: PE2 S2 (camera_head, --cam-sup-shift-weight 0 --cam-sup-randaug full, 400ep)
#   Stage 3: PE2 S2 + S3 hard (camera_head, --canonical-mode hard --canonical-hard-scale-mode independent_s0, 400ep)
#   Stage 4: Unified frozen downstream evaluation (Recon50K / Camera / VOC / BSDS / kNN / CachedLP / 90ep Online LP)
set -euo pipefail

REPO_DIR="/personal_fast_storage/GMAE"
VENV_GEO="${REPO_DIR}/.venv_geocalib/bin/python"
VENV_MAIN="${REPO_DIR}/.venv/bin/python"
DATA_ROOT="/projects/xts0030/public/datasets/imagenet"
CACHE_DIR="/projects/xts0030/public/cxx/gaussian_mae/cache"
INDEX_CACHE="${CACHE_DIR}/imagenet1k_index_v1.json.gz"
EXIF_CACHE="${CACHE_DIR}/imagenet1k_camera_labels_exif_v1.npz"
SHARD_DIR="${CACHE_DIR}/geocalib_shards_64_s4"
GEOCALIB_CACHE="${CACHE_DIR}/imagenet1k_camera_labels_geocalib_v1.npz"
HYBRID_CACHE="${CACHE_DIR}/imagenet1k_camera_labels_hybrid_exif_geocalib_v1.npz"
GEO_TORCH_HOME="${CACHE_DIR}/geocalib_torch_home"

RUN_ROOT="/projects/xts0030/public/cxx/gaussian_mae/runs/imagenet1k_vitb_pe2_cam_symbreak_20261203"
S2_RUN="${RUN_ROOT}/s2_weak_sup_hybrid_fullra/camera_head_seed44"
S23_RUN="${RUN_ROOT}/s23_weak_sup_hybrid_fullra_canon_hard/camera_head_seed44"
EVAL_ROOT="/projects/xts0030/public/cxx/gaussian_mae/evals/imagenet_s2_s23_downstream_20261207"
PIPE_DIR="${RUN_ROOT}/pipeline_s2_s23_1x8_20261207"

mkdir -p "$PIPE_DIR" "$SHARD_DIR" "$S2_RUN" "$S23_RUN" "$EVAL_ROOT"

export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1

on_err() {
    local rc=$?
    local line=$1
    # Do not write failure.json on low-priority preemption signals (SIGTERM=143, SIGKILL=137, SIGINT=130)
    if [[ "$rc" -eq 143 || "$rc" -eq 137 || "$rc" -eq 130 ]]; then
        echo "[S2+S23 Pipeline] Interrupted by signal (rc=$rc at line $line); preserving clean preemption state." >&2
        exit "$rc"
    fi
    "$VENV_MAIN" - "$PIPE_DIR/failure.json" "$rc" "$line" <<'PY' || true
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
echo "[S2+S23 Pipeline] Start $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "  EXIF_CACHE:   $EXIF_CACHE"
echo "  HYBRID_CACHE: $HYBRID_CACHE"
echo "  S2_RUN:       $S2_RUN"
echo "  S23_RUN:      $S23_RUN"
echo "  EVAL_ROOT:    $EVAL_ROOT"
echo "================================================================"

# ------------------------------------------------------------------
# Stage 0: Ensure EXIF cache exists (already precomputed on dev machine)
# ------------------------------------------------------------------
if [[ ! -f "$EXIF_CACHE" ]]; then
    echo "[Stage 0] EXIF cache missing; extracting with 32 CPU workers..."
    "$VENV_MAIN" "${REPO_DIR}/versions/imagenet_paper_exact_v2_cam_symbreak_20261203/tools/extract_imagenet_exif_camera.py" \
        --data-root "$DATA_ROOT" \
        --index-cache "$INDEX_CACHE" \
        --output "$EXIF_CACHE" \
        --workers 32
else
    echo "[Stage 0] EXIF cache present: $EXIF_CACHE"
fi

# ------------------------------------------------------------------
# Stage 1: Offline GeoCalib 64 shards (16 workers = 2/GPU across 8 GPUs) + Hybrid merge
# ------------------------------------------------------------------
if [[ ! -f "$HYBRID_CACHE" ]]; then
    echo "[Stage 1] Running resumable 64-shard GeoCalib extraction across 8x A100 (2 workers/GPU)..."
    NUM_SHARDS=64
    PIDS=()
    for w in $(seq 0 15); do
        gpu=$(( w % 8 ))
        s0=$(( w * 4 ))
        s1=$(( s0 + 1 ))
        s2=$(( s0 + 2 ))
        s3=$(( s0 + 3 ))
        echo "  [Stage 1] Worker $w on GPU $gpu -> shards $s0 $s1 $s2 $s3"
        (
            export CUDA_VISIBLE_DEVICES="$gpu"
            export TORCH_HOME="$GEO_TORCH_HOME"
            export OMP_NUM_THREADS=2
            export MKL_NUM_THREADS=2
            export OPENBLAS_NUM_THREADS=1
            exec "$VENV_GEO" "${REPO_DIR}/scripts/extract_imagenet_geocalib_fast.py" \
                --index-cache "$INDEX_CACHE" \
                --data-root "$DATA_ROOT" \
                --shard-dir "$SHARD_DIR" \
                --num-shards "$NUM_SHARDS" \
                --shard-ranks "$s0" "$s1" "$s2" "$s3" \
                --device cuda \
                --batch-size 64 \
                --chunk-images 2048 \
                --lm-stride 4 \
                --io-workers 4 \
                --progress-file "$PIPE_DIR/progress.json"
        ) > "${PIPE_DIR}/geocalib_worker_${w}.log" 2>&1 &
        PIDS+=($!)
    done

    FAIL=0
    for pid in "${PIDS[@]}"; do
        if ! wait "$pid"; then
            FAIL=1
        fi
    done
    if [[ "$FAIL" -ne 0 ]]; then
        echo "[Stage 1] One or more GeoCalib workers failed! Tail of logs:" >&2
        tail -n 20 "${PIPE_DIR}"/geocalib_worker_*.log >&2 || true
        exit 1
    fi

    echo "[Stage 1] All 64 GeoCalib shards done. Merging + Hybrid EXIF+GeoCalib + strict validation..."
    TORCH_HOME="$GEO_TORCH_HOME" "$VENV_GEO" "${REPO_DIR}/scripts/extract_imagenet_geocalib_fast.py" \
        --index-cache "$INDEX_CACHE" \
        --data-root "$DATA_ROOT" \
        --shard-dir "$SHARD_DIR" \
        --num-shards "$NUM_SHARDS" \
        --merge-and-hybrid \
        --geocalib-output "$GEOCALIB_CACHE" \
        --exif-cache "$EXIF_CACHE" \
        --hybrid-output "$HYBRID_CACHE"
    echo "[Stage 1] Hybrid cache ready: $HYBRID_CACHE"
else
    echo "[Stage 1] Hybrid cache already exists: $HYBRID_CACHE"
fi

# ------------------------------------------------------------------
# Stage 2: PE2 S2 (camera_head, --cam-sup-shift-weight 0 --cam-sup-randaug full)
# ------------------------------------------------------------------
if [[ ! -f "${S2_RUN}/completion.json" ]]; then
    echo "[Stage 2] Launching PE2 S2 (camera_head, focal-only hybrid weak sup + full RandAug)..."
    GMAE_RUN_DIR="$S2_RUN" \
        bash "${REPO_DIR}/scripts/launch_imagenet_pe2_cam_symbreak_1x8.sh" \
        s2_weak_sup camera_head \
        --cam-sup-cache "$HYBRID_CACHE" \
        --cam-sup-shift-weight 0 \
        --cam-sup-randaug full
    echo "[Stage 2] S2 completed!"
else
    echo "[Stage 2] S2 already completed: ${S2_RUN}/completion.json"
fi

# ------------------------------------------------------------------
# Stage 3: PE2 S2 + S3 hard (camera_head)
# ------------------------------------------------------------------
if [[ ! -f "${S23_RUN}/completion.json" ]]; then
    echo "[Stage 3] Launching PE2 S2 + S3 hard (camera_head, focal-only hybrid weak sup + full RandAug + hard canonical)..."
    GMAE_RUN_DIR="$S23_RUN" \
        bash "${REPO_DIR}/scripts/launch_imagenet_pe2_cam_symbreak_1x8.sh" \
        s2_weak_sup camera_head \
        --cam-sup-cache "$HYBRID_CACHE" \
        --cam-sup-shift-weight 0 \
        --cam-sup-randaug full \
        --canonical-mode hard \
        --canonical-hard-scale-mode independent_s0
    echo "[Stage 3] S2 + S3 hard completed!"
else
    echo "[Stage 3] S2 + S3 hard already completed: ${S23_RUN}/completion.json"
fi

# ------------------------------------------------------------------
# Stage 4: Unified Frozen Downstream Evaluation (Recon/Camera/VOC/BSDS/kNN/CachedLP/90ep Online LP)
# ------------------------------------------------------------------
if [[ ! -f "${EVAL_ROOT}/completion.json" ]]; then
    echo "[Stage 4] Running unified frozen downstream evaluation for S2 & S2+S3 hard..."
    "$VENV_MAIN" "${REPO_DIR}/scripts/run_s2_s23_downstream_1x8.py" \
        --s2-run "$S2_RUN" \
        --s23-run "$S23_RUN" \
        --eval-root "$EVAL_ROOT"
else
    echo "[Stage 4] Downstream evaluation already completed: ${EVAL_ROOT}/completion.json"
fi

"$VENV_MAIN" - "$PIPE_DIR/completion.json" "$HYBRID_CACHE" "$S2_RUN" "$S23_RUN" "$EVAL_ROOT" <<'PY'
import json, sys, datetime
from pathlib import Path
Path(sys.argv[1]).write_text(json.dumps({
    "status": "completed",
    "completed_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "hybrid_cache": sys.argv[2],
    "s2_run": sys.argv[3],
    "s23_run": sys.argv[4],
    "eval_root": sys.argv[5],
}, indent=2) + "\n")
PY
echo "[S2+S23 Pipeline] ALL STAGES COMPLETED at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
