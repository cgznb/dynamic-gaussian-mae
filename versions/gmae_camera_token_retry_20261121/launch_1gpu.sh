#!/usr/bin/env bash
set -euo pipefail

VERSION_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
TASK_LAUNCHER="/projects/xts0030/public/cxx/planned_tasks/gmae_camera_variants_20261121/launch_1gpu.sh"
RUN_ROOT="/projects/xts0030/public/cxx/gaussian_mae/runs/gmae_camera_token_retry_20261121"

mkdir -p "$RUN_ROOT"
export GMAE_CAMERA_RUN_ROOT="$RUN_ROOT"
export GMAE_GPU_POLL_SECONDS="15"

if [[ "${1:-}" == "--status" || "${1:-}" == "--check-only" ]]; then
    exec bash "$TASK_LAUNCHER" --variant camera_token "$@"
fi

exec bash "$TASK_LAUNCHER" --variant camera_token "$@"
