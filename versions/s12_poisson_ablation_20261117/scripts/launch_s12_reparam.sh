#!/usr/bin/env bash
set -euo pipefail
version_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
task_python="${GMAE_PYTHON:-/personal_fast_storage/GMAE/.venv/bin/python}"
exec "$task_python" "$version_dir/scripts/launch_s12_reparam.py" "$@"
