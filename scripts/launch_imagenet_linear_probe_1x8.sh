#!/usr/bin/env bash
# Convenience top-level wrapper for 1x8 ImageNet-1K 90-epoch Online Linear Probing suite.
set -euo pipefail

REPO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec bash "${REPO_DIR}/versions/imagenet_linear_probe_ddp_20261202/launch_1x8.sh" "$@"
