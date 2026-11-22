#!/usr/bin/env bash
set -euo pipefail
SUITE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${GMAE_PYTHON:-/personal_fast_storage/GMAE/.venv/bin/python}"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
exec "$PYTHON_BIN" -u "$SUITE_ROOT/source/run_fixed.py" --suite-root "$SUITE_ROOT" --gpu-count 4 "$@"
