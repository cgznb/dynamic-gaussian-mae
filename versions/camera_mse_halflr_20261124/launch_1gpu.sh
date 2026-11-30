#!/usr/bin/env bash
set -euo pipefail
pkg="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONNOUSERSITE=1
exec /personal_fast_storage/GMAE/.venv/bin/python -u "$pkg/launch.py" "$@"
