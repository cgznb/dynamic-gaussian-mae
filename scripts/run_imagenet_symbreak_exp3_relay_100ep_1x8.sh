#!/usr/bin/env bash
# Plan 2: Single-node 1x8 A100 low_priority full-speed sequential relay (100ep / 31,200 steps each; cosine=400ep):
#   Stage 1: S2 + --cam-sup-detach-encoder + --batched-rasterize (single-view, ~10-11h)
#   Stage 2: S1 Fix + S3 Hard (dual-crop shared photometric + detach gaussians + xview=0.1 + equiv=0.05 + hard canonical, ~19h)
#   Stage 3: S1 Fix + S2 (dual-crop shared photometric + detach gaussians + xview=0.1 + equiv=0.05 + hybrid GeoCalib+EXIF sup, ~19.5h)
#
# Uses isolated source copy s1_fix_closure_20261207/source (sealed versions/ untouched).
# Fully idempotent & preemption-resumable via per-stage completion.json (step >= TARGET_STEPS) and --auto-resume.
set -euo pipefail

REPO_DIR="/personal_fast_storage/GMAE"
PYTHON_BIN="${REPO_DIR}/.venv/bin/python"
RUN_ROOT="/projects/xts0030/public/cxx/gaussian_mae/runs/imagenet1k_vitb_pe2_cam_symbreak_20261203"
LAUNCHER="${RUN_ROOT}/s1_fix_closure_20261207/source/launch_1x8.sh"
HYBRID_CACHE="/projects/xts0030/public/cxx/gaussian_mae/cache/imagenet1k_camera_labels_hybrid_exif_geocalib_v1.npz"
RELAY_DIR="${RUN_ROOT}/exp3_relay_100ep_1x8_20261208"
TARGET_STEPS="${GMAE_EXP3_TARGET_STEPS:-31200}"

OUT_S1="${RUN_ROOT}/s2_weak_sup_hybrid_fullra_detach/camera_head_seed44"
OUT_S2="${RUN_ROOT}/s1_fix_shared_detach_w01_canon_hard/camera_head_seed44"
OUT_S3="${RUN_ROOT}/s1_fix_shared_detach_w01_s2_hybrid/camera_head_seed44"

mkdir -p "${RELAY_DIR}/logs" "$OUT_S1" "$OUT_S2" "$OUT_S3"

export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export GMAE_REPO_DIR="${REPO_DIR}"

CHILD_PID=""
PREEMPTED=0

on_signal() {
    local sig=$1
    local code=$2
    PREEMPTED=1
    echo "[Exp3-Relay] Received ${sig}; forwarding SIGTERM to child and exiting cleanly (${code})." >&2
    if [[ -n "$CHILD_PID" ]]; then
        kill -TERM "$CHILD_PID" 2>/dev/null || true
        wait "$CHILD_PID" 2>/dev/null || true
    fi
    pkill -TERM -P $$ 2>/dev/null || true
    exit "$code"
}
trap 'on_signal SIGTERM 143' TERM
trap 'on_signal SIGINT 130' INT

on_err() {
    local rc=$?
    local line=$1
    if [[ "$PREEMPTED" -eq 1 || "$rc" -eq 143 || "$rc" -eq 137 || "$rc" -eq 130 ]]; then
        echo "[Exp3-Relay] Interrupted by preemption signal (rc=$rc at line $line); leaving clean resume state." >&2
        exit "$rc"
    fi
    "$PYTHON_BIN" - "${RELAY_DIR}/failure.json" "$rc" "$line" <<'PY' || true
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

stage_is_done() {
    local outdir="$1"
    "$PYTHON_BIN" - "$outdir" "$TARGET_STEPS" <<'PY'
import json, sys
from pathlib import Path
comp = Path(sys.argv[1]) / "completion.json"
target = int(sys.argv[2])
if not comp.is_file():
    raise SystemExit(1)
try:
    data = json.loads(comp.read_text(encoding="utf-8"))
except Exception:
    raise SystemExit(1)
step = int(data.get("step") or 0)
raise SystemExit(0 if (data.get("status") == "completed" and step >= target) else 1)
PY
}

write_relay_progress() {
    local active_stage="$1"
    local completed_stages="$2"
    "$PYTHON_BIN" - "${RELAY_DIR}/progress.json" "$active_stage" "$completed_stages" "$TARGET_STEPS" <<'PY'
import json, os, sys, datetime
from pathlib import Path
p = Path(sys.argv[1])
payload = {
    "status": "running",
    "active_stage": sys.argv[2],
    "completed_stages": int(sys.argv[3]),
    "total_stages": 3,
    "target_steps_per_stage": int(sys.argv[4]),
    "updated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
}
tmp = p.with_name(f"{p.name}.tmp.{os.getpid()}")
tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
os.replace(tmp, p)
PY
}

run_stage() {
    local tag="$1"
    local outdir="$2"
    local completed_before="$3"
    shift 3

    if stage_is_done "$outdir"; then
        echo "[Exp3-Relay] Stage ${tag} already reached >=${TARGET_STEPS} steps (${outdir}/completion.json); skipping."
        return 0
    fi

    write_relay_progress "$tag" "$completed_before"
    echo "[Exp3-Relay] Launching ${tag} -> ${outdir} (max_steps=${TARGET_STEPS})..."

    GMAE_RUN_DIR="$outdir" \
    TORCH_EXTENSIONS_DIR="${REPO_DIR}/.cache/torch_extensions_exp3_${tag}_node0" \
    GMAE_TMPDIR="/tmp/gmae_exp3_${tag}" \
    bash "$LAUNCHER" "$@" --max-steps "$TARGET_STEPS" &
    CHILD_PID=$!
    local rc=0
    wait "$CHILD_PID" || rc=$?
    CHILD_PID=""

    if [[ "$rc" -ne 0 ]]; then
        if [[ "$PREEMPTED" -eq 1 || "$rc" -eq 143 || "$rc" -eq 137 || "$rc" -eq 130 ]]; then
            echo "[Exp3-Relay] Stage ${tag} interrupted by preemption (rc=${rc}); exiting cleanly." >&2
            exit "$rc"
        fi
        echo "[Exp3-Relay] Stage ${tag} FAILED with exit code ${rc}." >&2
        exit "$rc"
    fi

    if ! stage_is_done "$outdir"; then
        echo "[Exp3-Relay] ERROR: Stage ${tag} exited 0 without reaching >=${TARGET_STEPS} steps in ${outdir}/completion.json." >&2
        exit 1
    fi
    echo "[Exp3-Relay] Stage ${tag} COMPLETED."
}

echo "================================================================"
echo "[Exp3 Plan 2 Relay 1x8] Start $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "  TARGET_STEPS: ${TARGET_STEPS} (100 epochs @ 312 steps/epoch; cosine schedule=400ep)"
echo "  HYBRID_CACHE: ${HYBRID_CACHE}"
echo "  ORDER:        1) S2+detach -> 2) S1Fix+S3Hard -> 3) S1Fix+S2"
echo "================================================================"

test -f "$HYBRID_CACHE"

# Stage 1: S2 + --cam-sup-detach-encoder + --batched-rasterize
run_stage "s2_detach" "$OUT_S1" 0 \
    s2_weak_sup camera_head \
    --cam-sup-cache "$HYBRID_CACHE" \
    --cam-sup-shift-weight 0 \
    --cam-sup-randaug full \
    --cam-sup-detach-encoder \
    --batched-rasterize

# Stage 2: S1 Fix + S3 Hard
run_stage "s1fix_s3hard" "$OUT_S2" 1 \
    s1_dual_crop camera_head \
    --dual-crop-randaug photometric_shared \
    --xview-detach-gaussians \
    --xview-loss-weight 0.1 \
    --equiv-loss-weight 0.05 \
    --canonical-mode hard \
    --canonical-hard-scale-mode independent_s0

# Stage 3: S1 Fix + S2
run_stage "s1fix_s2" "$OUT_S3" 2 \
    s1_dual_crop camera_head \
    --dual-crop-randaug photometric_shared \
    --xview-detach-gaussians \
    --xview-loss-weight 0.1 \
    --equiv-loss-weight 0.05 \
    --cam-sup-cache "$HYBRID_CACHE" \
    --cam-sup-geom-mode ratio_wide_xy \
    --cam-sup-weight 0.05 \
    --cam-sup-focal-weight 1 \
    --cam-sup-shift-weight 0.5

"$PYTHON_BIN" - "${RELAY_DIR}/completion.json" "$TARGET_STEPS" "$OUT_S1" "$OUT_S2" "$OUT_S3" <<'PY'
import json, os, sys, datetime
from pathlib import Path
target = int(sys.argv[2])
entries = [
    ("s2_detach", Path(sys.argv[3])),
    ("s1fix_s3hard", Path(sys.argv[4])),
    ("s1fix_s2", Path(sys.argv[5])),
]
summary = {}
for name, d in entries:
    data = json.loads((d / "completion.json").read_text(encoding="utf-8"))
    assert data.get("status") == "completed" and int(data.get("step") or 0) >= target, f"Incomplete stage {name}"
    summary[name] = {
        "step": data.get("step"),
        "full_epochs_completed": data.get("full_epochs_completed"),
        "best_val_mse": data.get("best_val_mse"),
        "best_epoch": data.get("best_epoch"),
        "last_validation": data.get("last_validation"),
        "stop_reason": data.get("stop_reason"),
        "checkpoint": data.get("checkpoint"),
    }
out = Path(sys.argv[1])
tmp = out.with_name(f"{out.name}.tmp.{os.getpid()}")
tmp.write_text(json.dumps({
    "status": "completed",
    "completed_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "target_steps_per_stage": target,
    "stages": summary,
}, indent=2) + "\n", encoding="utf-8")
os.replace(tmp, out)
PY
echo "[Exp3 Plan 2 Relay 1x8] ALL 3 STAGES COMPLETED at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
