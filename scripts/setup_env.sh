#!/usr/bin/env bash
# Recreate the tested Linux x86_64 / Python 3.10 / CUDA 12.1 environment.
set -euo pipefail
gmae_repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
gmae_python="${GMAE_PYTHON:-python3.10}"
gmae_env="${GMAE_ENV:-$gmae_repo/.venv}"
"$gmae_python" - <<'PY'
import platform
import sys
if sys.version_info[:2] != (3, 10):
    raise SystemExit('Set GMAE_PYTHON to a Python 3.10 interpreter.')
if sys.platform != 'linux' or platform.machine() != 'x86_64':
    raise SystemExit('The pinned renderer wheels require Linux x86_64.')
PY
export PIP_CACHE_DIR="$gmae_repo/.cache/pip"
export TORCH_EXTENSIONS_DIR="$gmae_repo/.cache/torch_extensions"
mkdir -p "$PIP_CACHE_DIR" "$TORCH_EXTENSIONS_DIR" "$gmae_repo/.cache/wheels"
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
for item in json.loads((repo / 'installation/wheels-cu121.json').read_text())['wheels']:
    target = repo / '.cache/wheels' / item['filename']
    if not target.exists():
        partial = target.with_name(target.name + '.partial')
        print('Downloading:', item['filename'], flush=True)
        with urllib.request.urlopen(item['official_source'].split('#')[0], timeout=60) as response:
            with partial.open('wb') as output:
                for chunk in iter(lambda: response.read(8 * 1024 * 1024), b''):
                    output.write(chunk)
        partial.replace(target)
    digest = hashlib.sha256()
    with target.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    if digest.hexdigest() != item['sha256']:
        raise SystemExit('Wheel checksum mismatch; remove this cached file and retry: ' + str(target))
    print('Verified:', target.name, flush=True)
PY
"$gmae_env/bin/python" -m pip install --index-url https://pypi.org/simple pip==24.0 setuptools==69.5.1 wheel==0.45.1
"$gmae_env/bin/python" -m pip install --index-url https://pypi.org/simple \
    --find-links "$gmae_repo/.cache/wheels" -r "$gmae_repo/requirements-cu121.txt"
"$gmae_env/bin/python" -m pip install --no-deps --no-build-isolation -e "$gmae_repo"
"$gmae_env/bin/python" -m pip check
echo "Environment ready: $gmae_env"
