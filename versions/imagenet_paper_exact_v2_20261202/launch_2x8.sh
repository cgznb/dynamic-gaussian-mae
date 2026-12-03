#!/usr/bin/env bash
# 2x8 (16-GPU) DDP launcher for Paper-Exact v2 ImageNet-1K ViT-Base Pinhole GMAE.
# Delegates to launch_1x8.sh with NNODES=2, GMAE_GRAD_ACCUM=2 (16 * 128 * 2 = 4096).
set -euo pipefail

PKG_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export NNODES="${NNODES:-${MLP_WORKER_NUM:-${PET_NNODES:-2}}}"
export GMAE_GRAD_ACCUM="${GMAE_GRAD_ACCUM:-2}"
export GMAE_EXPECTED_WORLD_SIZE="${GMAE_EXPECTED_WORLD_SIZE:-16}"
exec bash "${PKG_DIR}/launch_1x8.sh" "$@"
