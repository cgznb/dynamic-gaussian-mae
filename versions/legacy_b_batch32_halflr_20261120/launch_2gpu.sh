#!/usr/bin/env bash
set -euo pipefail
task_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ ! -d "$task_dir/source_snapshot" ]]; then
    task_dir="/projects/xts0030/public/cxx/planned_tasks/gmae_legacy_b_batch32_halflr_20261120"
fi
task_python="${GMAE_PYTHON:-/personal_fast_storage/GMAE/.venv/bin/python}"
if [[ ! -x "$task_python" ]]; then
    echo "Python environment unavailable: $task_python" >&2
    exit 1
fi
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
launcher_args=()
launcher_background=0
launcher_has_mode=0
launcher_foreground=0
for task_arg in "$@"; do
    case "$task_arg" in
        --background) launcher_background=1 ;;
        --foreground) launcher_has_mode=1; launcher_foreground=1; launcher_args+=("$task_arg") ;;
        --check-only|--prepare-only|--status|--help|-h) launcher_has_mode=1; launcher_args+=("$task_arg") ;;
        *) launcher_args+=("$task_arg") ;;
    esac
done
if ((launcher_background && launcher_has_mode)); then
    echo 'Use --background by itself, without another execution mode.' >&2
    exit 2
fi
if ((!launcher_background && !launcher_has_mode)); then
    launcher_args+=(--foreground)
    launcher_foreground=1
fi
if ((launcher_foreground)); then
    echo 'Two independent B half-LR continuations: GPU0 fixed512; GPU1 fixed1024. Physical batch32, accumulation1.' >&2
fi
exec "$task_python" -u "$task_dir/source_snapshot/scripts/legacy_b_batch32_halflr_suite.py" "${launcher_args[@]}" --group fixed
