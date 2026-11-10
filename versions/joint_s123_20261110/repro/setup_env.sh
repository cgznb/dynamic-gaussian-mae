#!/usr/bin/env bash
# Install the independent Python 3.10 / cu121 environment used for CelebA.
set -euo pipefail
gmae_repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
gmae_python="${GMAE_PYTHON:-$gmae_repo/.cache/python/cpython-3.10.22-linux-x86_64-gnu/bin/python3.10}"
gmae_env="${GMAE_ENV:-$gmae_repo/.venv}"
export PIP_CACHE_DIR="$gmae_repo/.cache/pip"
export TMPDIR="$gmae_repo/.cache/tmp"
export TORCH_EXTENSIONS_DIR="$gmae_repo/.cache/torch_extensions"
export XDG_CACHE_HOME="$gmae_repo/.cache/xdg"
mkdir -p "$PIP_CACHE_DIR" "$TMPDIR" "$TORCH_EXTENSIONS_DIR" "$XDG_CACHE_HOME" "$gmae_repo/.cache/wheels"
if [[ ! -x "$gmae_python" ]]; then
    echo 'Set GMAE_PYTHON to an existing Python 3.10 interpreter.' >&2
    exit 1
fi
"$gmae_python" -c 'import sys; assert sys.version_info[:2] == (3, 10), sys.version'
if [[ ! -x "$gmae_env/bin/python" ]]; then
    "$gmae_python" -m venv "$gmae_env"
fi
"$gmae_env/bin/python" - "$gmae_repo" <<'PY'
import hashlib
import json
from pathlib import Path
import sys
import urllib.request

repo = Path(sys.argv[1])
for item in json.loads((repo / 'repro/wheels-cu121.json').read_text())['wheels']:
    target = repo / '.cache/wheels' / item['filename']
    if not target.exists():
        partial = target.with_suffix(target.suffix + '.partial')
        urllib.request.urlretrieve(item['official_source'].split('#')[0], partial)
        partial.replace(target)
    digest = hashlib.sha256()
    with target.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    if digest.hexdigest() != item['sha256']:
        raise RuntimeError('Wheel checksum mismatch: ' + str(target))
    print('Verified:', target.name, flush=True)
PY
"$gmae_env/bin/python" -m pip install --index-url https://pypi.org/simple pip==24.0 setuptools==69.5.1
"$gmae_env/bin/python" -m pip install --index-url https://pypi.org/simple \
    --find-links "$gmae_repo/.cache/wheels" -r "$gmae_repo/repro/requirements-cu121.txt"
"$gmae_env/bin/python" -m pip check
echo "Environment ready: $gmae_env"
