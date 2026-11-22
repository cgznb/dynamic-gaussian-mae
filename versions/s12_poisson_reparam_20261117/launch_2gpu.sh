#!/usr/bin/env bash
set -euo pipefail
s12_version_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
s12_python="${GMAE_PYTHON:-/personal_fast_storage/GMAE/.venv/bin/python}"
exec "$s12_python" "$s12_version_dir/scripts/run_2gpu.py" "$@"
