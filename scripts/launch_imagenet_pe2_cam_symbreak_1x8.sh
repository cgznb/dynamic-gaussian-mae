#!/usr/bin/env bash
set -euo pipefail
REPO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec bash "${REPO_DIR}/versions/imagenet_paper_exact_v2_cam_symbreak_20261203/launch_1x8.sh" "$@"
