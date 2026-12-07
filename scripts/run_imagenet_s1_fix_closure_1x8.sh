#!/usr/bin/env bash
# 1x8 A100 low_priority sequential 2-task closure for Dual-Crop Fix:
#   Task 1: Dual-Crop Fixed camera_head (shared photometric RandAug + xview_detach_gaussians + xview=0.1 + equiv=0.05) -> 100ep (31,200 steps)
#   Task 2: Dual-Crop Identical-Config fixed control (exact same flags, --variant fixed) -> 100ep (31,200 steps)
#
# Uses isolated source copy under s1_fix_closure_20261207/source (sealed versions/ untouched).
# Keeps --epochs 400 (cosine LR continuity) with --max-steps 31200 (100ep clean stop), bs=64, accum=8, eff_bs=4096, --auto-resume.
set -euo pipefail

REPO_DIR="/personal_fast_storage/GMAE"
PYTHON_BIN="${REPO_DIR}/.venv/bin/python"
RUN_ROOT="/projects/xts0030/public/cxx/gaussian_mae/runs/imagenet1k_vitb_pe2_cam_symbreak_20261203"
CLOS_DIR="${RUN_ROOT}/s1_fix_closure_20261207"
LAUNCHER="${CLOS_DIR}/source/launch_1x8.sh"
RUN_BASE="${RUN_ROOT}/s1_fix_shared_detach_w01"
TARGET_STEPS="${GMAE_S1FIX_TARGET_STEPS:-31200}"

mkdir -p "${CLOS_DIR}/logs" "${RUN_BASE}"

export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export GMAE_REPO_DIR="${REPO_DIR}"

CHILD_PID=""
PREEMPTED=0

on_signal() {
    local sig=$1
    local code=$2
    PREEMPTED=1
    echo "[S1-Fix-Closure] Received ${sig}; forwarding SIGTERM to child and exiting cleanly (${code})." >&2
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
        echo "[S1-Fix-Closure] Interrupted by preemption signal (rc=$rc at line $line); leaving clean resume state." >&2
        exit "$rc"
    fi
    "$PYTHON_BIN" - "${CLOS_DIR}/failure.json" "$rc" "$line" <<'PY' || true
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

write_closure_progress() {
    local active_stage="$1"
    local completed_stages="$2"
    "$PYTHON_BIN" - "${CLOS_DIR}/progress.json" "$active_stage" "$completed_stages" "$TARGET_STEPS" <<'PY'
import json, os, sys, datetime
from pathlib import Path
p = Path(sys.argv[1])
payload = {
    "status": "running",
    "active_stage": sys.argv[2],
    "completed_stages": int(sys.argv[3]),
    "total_stages": 2,
    "target_steps_per_stage": int(sys.argv[4]),
    "updated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
}
tmp = p.with_name(f"{p.name}.tmp.{os.getpid()}")
tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
os.replace(tmp, p)
PY
}

echo "================================================================"
echo "[S1-Fix 2-Task Closure 1x8] Start $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "  TARGET_STEPS: ${TARGET_STEPS} (100 epochs @ 312 steps/epoch; cosine schedule=400ep)"
echo "  FIX FLAGS:    --dual-crop-randaug photometric_shared --xview-detach-gaussians --xview-loss-weight 0.1 --equiv-loss-weight 0.05"
echo "  ORDER:        Task 1 (camera_head) -> Task 2 (fixed)"
echo "================================================================"

VARIANTS=("camera_head" "fixed")
completed_count=0

for variant in "${VARIANTS[@]}"; do
    outdir="${RUN_BASE}/${variant}_seed44"
    stage_label="s1_fix_shared_detach_w01/${variant}"

    if stage_is_done "$outdir"; then
        echo "[S1-Fix-Closure] Stage ${stage_label} already reached >=${TARGET_STEPS} steps (${outdir}/completion.json); skipping."
        completed_count=$((completed_count + 1))
        continue
    fi

    write_closure_progress "$stage_label" "$completed_count"
    echo "[S1-Fix-Closure] Launching ${stage_label} -> ${outdir} (max_steps=${TARGET_STEPS})..."

    GMAE_RUN_DIR="$outdir" \
    TORCH_EXTENSIONS_DIR="${REPO_DIR}/.cache/torch_extensions_s1_fix_${variant}_node0" \
    GMAE_TMPDIR="/tmp/gmae_s1fix_${variant}" \
    bash "$LAUNCHER" s1_dual_crop "$variant" \
        --dual-crop-randaug photometric_shared \
        --xview-detach-gaussians \
        --xview-loss-weight 0.1 \
        --equiv-loss-weight 0.05 \
        --max-steps "$TARGET_STEPS" &
    CHILD_PID=$!
    rc=0
    wait "$CHILD_PID" || rc=$?
    CHILD_PID=""

    if [[ "$rc" -ne 0 ]]; then
        if [[ "$PREEMPTED" -eq 1 || "$rc" -eq 143 || "$rc" -eq 137 || "$rc" -eq 130 ]]; then
            echo "[S1-Fix-Closure] Stage ${stage_label} interrupted by preemption (rc=${rc}); exiting cleanly." >&2
            exit "$rc"
        fi
        echo "[S1-Fix-Closure] Stage ${stage_label} FAILED with exit code ${rc}." >&2
        exit "$rc"
    fi

    if ! stage_is_done "$outdir"; then
        echo "[S1-Fix-Closure] ERROR: Stage ${stage_label} exited 0 without reaching >=${TARGET_STEPS} steps in ${outdir}/completion.json." >&2
        exit 1
    fi

    completed_count=$((completed_count + 1))
    echo "[S1-Fix-Closure] Stage ${stage_label} COMPLETED (${completed_count}/2)."
done

"$PYTHON_BIN" - "${CLOS_DIR}/completion.json" "$RUN_BASE" "$TARGET_STEPS" <<'PY'
import json, os, sys, datetime
from pathlib import Path
run_base = Path(sys.argv[2])
target = int(sys.argv[3])
summary = {}
for variant in ("camera_head", "fixed"):
    comp_path = run_base / f"{variant}_seed44" / "completion.json"
    data = json.loads(comp_path.read_text(encoding="utf-8"))
    assert data.get("status") == "completed" and int(data.get("step") or 0) >= target, f"Incomplete stage {variant}"
    summary[variant] = {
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
echo "[S1-Fix 2-Task Closure 1x8] BOTH TASKS COMPLETED at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
