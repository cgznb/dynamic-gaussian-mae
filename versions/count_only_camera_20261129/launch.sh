#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="/personal_fast_storage/GMAE/.venv/bin/python"

exec "${PYTHON}" -u "${ROOT}/scripts/run_suite.py" "$@"
