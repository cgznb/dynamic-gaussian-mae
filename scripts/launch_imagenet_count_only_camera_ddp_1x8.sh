#!/usr/bin/env bash
# Convenience top-level wrapper for 1x8 ImageNet-1K ViT-Base Count-only + Camera GMAE DDP runs.
set -euo pipefail

REPO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec bash "${REPO_DIR}/versions/imagenet_count_only_camera_ddp_20261202/launch_1x8.sh" "$@"
