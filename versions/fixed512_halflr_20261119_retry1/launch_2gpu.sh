#!/usr/bin/env bash
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
py="${GMAE_PYTHON:-/personal_fast_storage/GMAE/.venv/bin/python}"
case "${1:-}" in
  --background) shift ;;
  --status|--check-only|--prepare-only|--foreground|--help|-h) ;;
  *) set -- --foreground "$@" ;;
esac
exec "$py" -u "$here/source_snapshot/scripts/halflr_suite.py" "$@"
