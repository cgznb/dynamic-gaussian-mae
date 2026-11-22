#!/usr/bin/env bash
set -euo pipefail
s12_resume_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
s12_resume_python="${GMAE_PYTHON:-/personal_fast_storage/GMAE/.venv/bin/python}"
export PYTHONDONTWRITEBYTECODE=1
exec "$s12_resume_python" -B "$s12_resume_dir/scripts/resume_2gpu.py" "$@"
