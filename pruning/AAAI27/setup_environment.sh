#!/usr/bin/env bash
set -euo pipefail

ARTIFACT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BOOTSTRAP="${PYTHON_BOOTSTRAP:-python3}"
VENV_DIR="$ARTIFACT_ROOT/.venv"

"$PYTHON_BOOTSTRAP" -m venv "$VENV_DIR"
"$VENV_DIR/bin/python" -m pip install \
  --requirement "$ARTIFACT_ROOT/environment/build-requirements.lock"
"$VENV_DIR/bin/python" -m pip install \
  --build-constraint "$ARTIFACT_ROOT/environment/build-requirements.lock" \
  --requirement "$ARTIFACT_ROOT/environment/requirements.lock"
"$VENV_DIR/bin/python" "$ARTIFACT_ROOT/test_installation.py"

echo
echo "[OK] Environment installed and all automatic tests passed: $VENV_DIR"
