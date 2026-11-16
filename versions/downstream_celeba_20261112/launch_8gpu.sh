#!/usr/bin/env bash
set -euo pipefail
SUITE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${GMAE_PYTHON:-}" ]]; then
  PYTHON_BIN="$GMAE_PYTHON"
elif [[ -x "$SUITE_ROOT/.venv/bin/python" ]]; then
  PYTHON_BIN="$SUITE_ROOT/.venv/bin/python"
elif [[ -x /personal_fast_storage/GMAE/.venv/bin/python ]]; then
  PYTHON_BIN=/personal_fast_storage/GMAE/.venv/bin/python
else
  PYTHON_BIN=python3
fi
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"
export PYTHONUNBUFFERED=1
exec "$PYTHON_BIN" -u "$SUITE_ROOT/source/runner.py" --suite-root "$SUITE_ROOT" "$@" --num-gpus 8
