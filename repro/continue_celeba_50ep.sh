#!/usr/bin/env bash
# Continue the completed two-epoch baseline to 50 total epochs.
set -euo pipefail
repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export GMAE_RUN_DIR="${GMAE_RUN_DIR:-/projects/xts0030/public/cxx/gaussian_mae/runs/celeba_50ep_seed44_b32_v1}"
export GMAE_BATCH_SIZE=32
resume_checkpoint="$GMAE_RUN_DIR/last.pt"
if [[ ! -f "$resume_checkpoint" ]]; then
    resume_checkpoint="$repo_dir/runs/celeba_2ep_seed44_b32_v1/last.pt"
fi
exec bash "$repo_dir/repro/launch_celeba.sh" \
    --epochs 50 --resume "$resume_checkpoint" "$@"
