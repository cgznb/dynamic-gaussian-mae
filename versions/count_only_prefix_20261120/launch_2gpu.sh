#!/usr/bin/env bash
set -euo pipefail
count_prefix_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
count_prefix_python="${GMAE_PYTHON:-/personal_fast_storage/GMAE/.venv/bin/python}"
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
exec "$count_prefix_python" -u "$count_prefix_dir/scripts/run_2gpu.py" "$@"
