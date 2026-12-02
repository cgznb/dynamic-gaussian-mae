#!/usr/bin/env bash
# Convenience top-level wrapper for 2x8 ImageNet-1K ViT-Base Camera GMAE DDP runs.
set -euo pipefail

REPO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec bash "${REPO_DIR}/versions/imagenet_camera_ddp_20261130/launch_2x8.sh" "$@"
