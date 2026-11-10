#!/usr/bin/env bash
# Fresh legacy dynamic32 experiment; choose an idle GPU automatically.
set -euo pipefail
repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec "$repo_dir/.venv/bin/python" -u "$repo_dir/repro/run_dynamic32_no_warmup.py" "$@"
