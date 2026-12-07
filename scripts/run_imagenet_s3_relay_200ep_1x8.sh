#!/usr/bin/env bash
# Plan B: Single-node 1x8 A100 low_priority full-speed sequential relay for S3 symmetry-breaking:
#   Stage 1: s3_canon_hard / camera_head  (resume ep50 -> ep200, max_steps=62400)
#   Stage 2: s3_canon_hard / fixed        (resume ep57 -> ep200, max_steps=62400)
#   Stage 3: s3_canon_soft / camera_head  (fresh  ep0  -> ep200, max_steps=62400)
#
# All stages keep --epochs 400 (preserving exact cosine LR schedule for optional 200->400 continuation),
# world=8, per_gpu_batch=128, grad_accum=4, effective_batch_size=4096, and --auto-resume.
# Sealed package versions/imagenet_paper_exact_v2_cam_symbreak_20261203 is invoked untouched.
set -euo pipefail

REPO_DIR="/personal_fast_storage/GMAE"
PYTHON_BIN="${REPO_DIR}/.venv/bin/python"
LAUNCHER="${REPO_DIR}/scripts/launch_imagenet_pe2_cam_symbreak_1x8.sh"
RUN_ROOT="/projects/xts0030/public/cxx/gaussian_mae/runs/imagenet1k_vitb_pe2_cam_symbreak_20261203"
RELAY_DIR="${RUN_ROOT}/relay_s3_200ep_1x8_20261207"
TARGET_STEPS="${GMAE_S3_TARGET_STEPS:-62400}"

mkdir -p "${RELAY_DIR}/logs"

export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1

CHILD_PID=""
PREEMPTED=0

on_signal() {
    local sig=$1
    local code=$2
    PREEMPTED=1
    echo "[S3-Relay] Received ${sig}; forwarding SIGTERM to child and exiting cleanly (${code})." >&2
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
        echo "[S3-Relay] Interrupted by preemption signal (rc=$rc at line $line); leaving clean resume state." >&2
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

echo "================================================================"
echo "[S3-Relay 1x8 Plan B] Start $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "  TARGET_STEPS: ${TARGET_STEPS} (200 epochs @ 312 steps/epoch; cosine schedule=400ep)"
echo "  ORDER:        s3_canon_hard/camera_head -> s3_canon_hard/fixed -> s3_canon_soft/camera_head"
echo "================================================================"

STAGES=(
    "s3_canon_hard:camera_head"
    "s3_canon_hard:fixed"
    "s3_canon_soft:camera_head"
)

completed_count=0
for spec in "${STAGES[@]}"; do
    IFS=: read -r preset variant <<< "$spec"
    outdir="${RUN_ROOT}/${preset}/${variant}_seed44"
    stage_label="${preset}/${variant}"

    if stage_is_done "$outdir"; then
        echo "[S3-Relay] Stage ${stage_label} already reached >=${TARGET_STEPS} steps (${outdir}/completion.json); skipping."
        completed_count=$((completed_count + 1))
        continue
    fi

    write_relay_progress "$stage_label" "$completed_count"
    echo "[S3-Relay] Launching stage ${stage_label} -> ${outdir} (max_steps=${TARGET_STEPS})..."

    bash "$LAUNCHER" "$preset" "$variant" --max-steps "$TARGET_STEPS" &
    CHILD_PID=$!
    rc=0
    wait "$CHILD_PID" || rc=$?
    CHILD_PID=""

    if [[ "$rc" -ne 0 ]]; then
        if [[ "$PREEMPTED" -eq 1 || "$rc" -eq 143 || "$rc" -eq 137 || "$rc" -eq 130 ]]; then
            echo "[S3-Relay] Stage ${stage_label} interrupted by preemption (rc=${rc}); exiting cleanly." >&2
            exit "$rc"
        fi
        echo "[S3-Relay] Stage ${stage_label} FAILED with exit code ${rc}." >&2
        exit "$rc"
    fi

    if ! stage_is_done "$outdir"; then
        echo "[S3-Relay] ERROR: Stage ${stage_label} exited 0 without reaching >=${TARGET_STEPS} steps in ${outdir}/completion.json." >&2
        exit 1
    fi

    completed_count=$((completed_count + 1))
    echo "[S3-Relay] Stage ${stage_label} COMPLETED (${completed_count}/3)."
done

"$PYTHON_BIN" - "${RELAY_DIR}/completion.json" "$RUN_ROOT" "$TARGET_STEPS" <<'PY'
import json, os, sys, datetime
from pathlib import Path
run_root = Path(sys.argv[2])
target = int(sys.argv[3])
stages = [
    ("s3_canon_hard", "camera_head"),
    ("s3_canon_hard", "fixed"),
    ("s3_canon_soft", "camera_head"),
]
summary = {}
for preset, variant in stages:
    comp_path = run_root / preset / f"{variant}_seed44" / "completion.json"
    data = json.loads(comp_path.read_text(encoding="utf-8"))
    assert data.get("status") == "completed" and int(data.get("step") or 0) >= target, f"Incomplete stage {preset}/{variant}"
    summary[f"{preset}/{variant}"] = {
        "step": data.get("step"),
        "full_epochs_completed": data.get("full_epochs_completed"),
        "best_val_mse": data.get("best_val_mse"),
        "best_epoch": data.get("best_epoch"),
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
echo "[S3-Relay 1x8 Plan B] ALL 3 STAGES COMPLETED at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
