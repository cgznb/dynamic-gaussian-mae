#!/usr/bin/env bash
set -euo pipefail
task_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
task_python="${GMAE_PYTHON:-/personal_fast_storage/GMAE/.venv/bin/python}"
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
exec "$task_python" -u "$task_dir/resume_suite.py" "$@"
