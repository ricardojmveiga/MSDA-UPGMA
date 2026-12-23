#!/usr/bin/env bash
# Set up + run the MSDA-UPGMA regression suite on a Mac (Apple Silicon / arm64 or Intel).
#
#   bash tests/run_on_mac.sh              # create venv, install deps, run the full suite
#   bash tests/run_on_mac.sh --no-torch   # skip torch (algorithm+reproductions only; device tests skip)
#
# The device layer auto-selects the Apple GPU (Metal/MPS) when torch is installed. The full
# requirements.txt is NOT used here - it lists Intel-only packages (intel-extension-for-pytorch,
# oneccl-bind-pt) that have no macOS wheels; this installs the curated cross-platform subset.
#
# Overridable: MSDA_MAC_VENV (venv path), MSDA_MAC_PY (python interpreter).
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"          # .../MSDA-UPGMA/tests
BUNDLE="$(dirname "$HERE")"                     # .../MSDA-UPGMA
VENV="${MSDA_MAC_VENV:-$BUNDLE/.venv_mac}"      # gitignored
WITH_TORCH=1
[ "${1:-}" = "--no-torch" ] && WITH_TORCH=0

# Pick a Python 3.11-3.13 (3.14 is too new for some sci-stack wheels).
PYBIN="${MSDA_MAC_PY:-}"
if [ -z "$PYBIN" ]; then
  for cand in python3.13 python3.12 python3.11 \
              /opt/homebrew/bin/python3.13 /opt/homebrew/bin/python3.12; do
    if command -v "$cand" >/dev/null 2>&1; then PYBIN="$cand"; break; fi
  done
fi
if [ -z "$PYBIN" ]; then
  echo "ERROR: need Python 3.11-3.13 (e.g. 'brew install python@3.13'); system python is $(python3 -V 2>&1)." >&2
  exit 1
fi

echo ">> [1/4] venv at $VENV using $PYBIN ($("$PYBIN" -V 2>&1))"
[ -d "$VENV" ] || "$PYBIN" -m venv "$VENV"
"$VENV/bin/pip" install -q --upgrade pip

echo ">> [2/4] installing cross-platform deps (numpy scipy scikit-learn KDEpy pyyaml pytest$( [ $WITH_TORCH = 1 ] && echo ' torch'))"
"$VENV/bin/pip" install -q numpy scipy scikit-learn KDEpy pyyaml pytest
[ "$WITH_TORCH" = 1 ] && "$VENV/bin/pip" install -q torch

echo ">> [3/4] detected device:"
"$VENV/bin/python" -c "import sys; sys.path.insert(0, '$BUNDLE/scripts/python'); \
import importlib.util as u; \
print('   ', __import__('device_utils').device_report()) if u.find_spec('torch') else print('    torch not installed (device tests will skip)')" \
  2>/dev/null || echo "    (device report needs torch)"

echo ">> [4/4] running the suite"
exec "$VENV/bin/python" -m pytest "$HERE" -q --no-header -p no:cacheprovider
