#!/usr/bin/env bash
# Continue the completed intensity pilot to 50 cumulative epochs, with the same recipe.
set -euo pipefail
repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
experiment_root="${GMAE_INTENSITY_ROOT:-/projects/xts0030/public/cxx/gaussian_mae/experiments/intensity_poisson_20261105}"
export GMAE_INTENSITY_ROOT="$experiment_root"
export GMAE_INTENSITY_RUN_DIR="${GMAE_INTENSITY_RUN_DIR:-$experiment_root/intensity_50ep_seed44_b32_v1}"
resume_checkpoint="$GMAE_INTENSITY_RUN_DIR/last.pt"
if [[ ! -s "$resume_checkpoint" ]]; then
    echo "A prepared intensity checkpoint is required for strict continuation: $resume_checkpoint" >&2
    exit 1
fi
exec bash "$repo_dir/repro/launch_intensity_celeba.sh" \
    --epochs 50 --log-every 50 --resume "$resume_checkpoint" "$@"
