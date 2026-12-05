#!/usr/bin/env bash
set -euo pipefail
PKG_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export NNODES="${NNODES:-${MLP_WORKER_NUM:-${PET_NNODES:-2}}}"
export GMAE_EXPECTED_WORLD_SIZE="${GMAE_EXPECTED_WORLD_SIZE:-16}"
# The 1x8 launcher computes accumulation separately for single/dual-view presets.
exec bash "${PKG_DIR}/launch_1x8.sh" "$@"
