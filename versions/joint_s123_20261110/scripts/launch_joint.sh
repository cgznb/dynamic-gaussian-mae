#!/usr/bin/env bash
# Queue a sealed, independent joint run on the first completely idle GPU.
set -euo pipefail
joint_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
joint_python="${JOINT_PYTHON:-/personal_fast_storage/GMAE/.venv/bin/python}"
exec "$joint_python" -u "$joint_root/scripts/launch_joint.py" "$@"
