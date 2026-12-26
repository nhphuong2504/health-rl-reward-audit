#!/usr/bin/env bash
# Creates .venv with the pinned packages, then runs the offline tests.
set -euo pipefail
cd "$(dirname "$0")"
if command -v uv >/dev/null; then
  uv venv --python 3.12 .venv
  uv pip install --python .venv/bin/python -r requirements.txt
else
  py=""
  for each in python3.12 python3.13 python3.14 python3; do
    if command -v "$each" >/dev/null && "$each" -c 'import sys; sys.exit(sys.version_info < (3, 12))'; then
      py=$each; break
    fi
  done
  [ -n "$py" ] || { echo "Needs Python 3.12 or newer, or uv: https://docs.astral.sh/uv/"; exit 1; }
  "$py" -m venv .venv
  .venv/bin/python -m pip install -r requirements.txt
fi
.venv/bin/python -m pytest -q
echo "Ready. Next: source .venv/bin/activate"
