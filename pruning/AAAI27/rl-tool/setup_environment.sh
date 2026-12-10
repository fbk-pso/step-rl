#!/usr/bin/env bash
set -euo pipefail

RLTOOL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
RLTOOL_PYTHON_BOOTSTRAP="${RLTOOL_PYTHON_BOOTSTRAP:-python3.14}"
RLTOOL_CARGO_HOME="$RLTOOL_ROOT/.cargo"
RLTOOL_RUSTUP_HOME="$RLTOOL_ROOT/.rustup"
RLTOOL_VENV="$RLTOOL_ROOT/.venv"

export CARGO_HOME="$RLTOOL_CARGO_HOME"
export RUSTUP_HOME="$RLTOOL_RUSTUP_HOME"
export PATH="$CARGO_HOME/bin:$PATH"

if ! command -v cargo >/dev/null 2>&1; then
    RLTOOL_RUSTUP_TMP="$(mktemp -d)"
    trap 'rm -rf -- "$RLTOOL_RUSTUP_TMP"' EXIT
    curl --proto '=https' --tlsv1.2 -fL \
        https://sh.rustup.rs \
        -o "$RLTOOL_RUSTUP_TMP/rustup-init.sh"
    sh "$RLTOOL_RUSTUP_TMP/rustup-init.sh" \
        -y --no-modify-path --profile minimal
fi

if [[ ! -x "$RLTOOL_VENV/bin/python" ]]; then
    "$RLTOOL_PYTHON_BOOTSTRAP" -m venv "$RLTOOL_VENV"
fi

"$RLTOOL_VENV/bin/python" -m pip install --upgrade \
    pip setuptools wheel maturin
"$RLTOOL_VENV/bin/python" -m pip install \
    -r "$RLTOOL_ROOT/requirements.lock"
"$RLTOOL_VENV/bin/python" -m pip install \
    "$RLTOOL_ROOT/tamerlite/rustamer"
"$RLTOOL_VENV/bin/python" -m pip install \
    "$RLTOOL_ROOT/tamerlite"
"$RLTOOL_VENV/bin/python" -m pip install \
    "$RLTOOL_ROOT/tamerlite4rl/rustamer4rl"
"$RLTOOL_VENV/bin/python" -m pip install \
    "$RLTOOL_ROOT/tamerlite4rl"
"$RLTOOL_VENV/bin/python" -m pip install "$RLTOOL_ROOT"
"$RLTOOL_VENV/bin/python" -m pip check
"$RLTOOL_VENV/bin/python" "$RLTOOL_ROOT/verify_environment.py"
for RLTOOL_BENCHMARK in majsp kitting matchcellar t_plant_watering; do
    "$RLTOOL_VENV/bin/python" \
        "$RLTOOL_ROOT/scripts/run_artifact_traces.py" \
        "$RLTOOL_BENCHMARK" --check
done
