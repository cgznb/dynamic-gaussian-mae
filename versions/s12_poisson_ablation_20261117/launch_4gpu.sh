#!/usr/bin/env bash
set -euo pipefail
s12_ablation_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
s12_ablation_python="${GMAE_PYTHON:-/personal_fast_storage/GMAE/.venv/bin/python}"
exec "$s12_ablation_python" "$s12_ablation_dir/scripts/run_4gpu.py" "$@"
