#!/usr/bin/env bash
set -euo pipefail
SUITE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python3 -m venv --system-site-packages "$SUITE_ROOT/.venv"
"$SUITE_ROOT/.venv/bin/python" -m pip install 'numpy>=1.24,<2' 'Pillow>=9' 'einops>=0.7'
"$SUITE_ROOT/.venv/bin/python" -c 'import torch; print("PyTorch:", torch.__version__, "CUDA:", torch.version.cuda); assert torch.version.cuda is not None, "Install a CUDA PyTorch wheel compatible with this machine first"'
