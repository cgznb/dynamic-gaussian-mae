#!/usr/bin/env bash
# Convenience top-level wrapper for Paper-Exact v2 ImageNet-1K 2x8 DDP runs (fixed / camera_head / camera_token).
set -euo pipefail

REPO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec bash "${REPO_DIR}/versions/imagenet_paper_exact_v2_20261202/launch_2x8.sh" "$@"
