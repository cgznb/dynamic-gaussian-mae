#!/usr/bin/env bash
set -euo pipefail
task_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
task_python="${GMAE_PYTHON:-/personal_fast_storage/GMAE/.venv/bin/python}"
if [[ ! -x "$task_python" ]]; then
    echo "Python environment unavailable: $task_python" >&2
    exit 1
fi
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
exec "$task_python" -u "$task_dir/scripts/three_task_suite.py" "$@"
