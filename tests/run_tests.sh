#!/usr/bin/env bash
# Run the MSDA-UPGMA regression suite with the active python.
# Requires numpy, scipy, scikit-learn, pytest (+ KDEpy for the ISJ test; it skips if absent).
#
#   bash tests/run_tests.sh             # run everything
#   bash tests/run_tests.sh -k table2   # run a subset
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
exec python3 -m pytest "$HERE" -v --no-header -p no:cacheprovider "$@"