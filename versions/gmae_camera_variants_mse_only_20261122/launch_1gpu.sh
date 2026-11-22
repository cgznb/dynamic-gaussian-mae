#!/usr/bin/env bash
set -euo pipefail

# Isolated launcher for the reconstruction-only camera experiment.  It uses
# the existing managed GPU queue but never reuses the prior-supervised runs.
TASK_LAUNCHER="/projects/xts0030/public/cxx/planned_tasks/gmae_camera_variants_20261121/launch_1gpu.sh"
RUN_ROOT="/projects/xts0030/public/cxx/gaussian_mae/runs/gmae_camera_variants_mse_only_20261122"

export GMAE_CAMERA_RUN_ROOT="$RUN_ROOT"
export GMAE_GPU_POLL_SECONDS="15"
export GMAE_EPOCHS="200"
export GMAE_LR_DROP_EPOCH="100"
export GMAE_LR_DROP_FACTOR="0.5"
export GMAE_EARLY_STOPPING_PATIENCE="15"

exec bash "$TASK_LAUNCHER" "$@"
