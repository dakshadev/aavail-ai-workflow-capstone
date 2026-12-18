#!/usr/bin/env bash
# Run the complete test suite in the isolated test environment.
# Usage: ./run_tests.sh [extra pytest args...]
set -euo pipefail
cd "$(dirname "$0")"

# Separate models_test/, logs_test/, tests/_output/ from production artifacts.
export AAVAIL_ENV=test

if [ -x ".venv/bin/python" ]; then
  PY=".venv/bin/python"
elif [ -x ".venv/Scripts/python.exe" ]; then
  PY=".venv/Scripts/python.exe"
else
  PY="${PYTHON:-python}"
fi

exec "$PY" -m pytest -q tests "$@"
