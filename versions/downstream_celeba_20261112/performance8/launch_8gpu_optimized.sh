#!/usr/bin/env bash
set -euo pipefail
SUITE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${GMAE_PYTHON:-}" ]]; then
  PYTHON_BIN="$GMAE_PYTHON"
elif [[ -x "$SUITE_ROOT/.venv/bin/python" ]]; then
  PYTHON_BIN="$SUITE_ROOT/.venv/bin/python"
else
  PYTHON_BIN=/personal_fast_storage/GMAE/.venv/bin/python
fi
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
exec "$PYTHON_BIN" -u "$SUITE_ROOT/performance8/optimized_runner.py" --suite-root "$SUITE_ROOT" "$@"
