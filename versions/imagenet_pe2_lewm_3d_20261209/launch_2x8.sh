#!/usr/bin/env bash
set -euo pipefail
PKG_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export NNODES="${NNODES:-${MLP_WORKER_NUM:-${PET_NNODES:-2}}}"
export GMAE_EXPECTED_WORLD_SIZE="${GMAE_EXPECTED_WORLD_SIZE:-16}"
export GMAE_EXPECTED_EFF_BATCH="${GMAE_EXPECTED_EFF_BATCH:-4096}"
# 2x8 = 16 ranks; lewm3d presets use batch 64 and therefore accumulation 4096/16/64 = 4.
exec bash "${PKG_DIR}/launch_1x8.sh" "$@"
