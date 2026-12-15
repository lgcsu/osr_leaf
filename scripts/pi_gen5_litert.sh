#!/usr/bin/env bash
# Install LiteRT (the TFLite runtime successor) into a venv on a Pi 5 / CM5
# running 64-bit Raspberry Pi OS Lite. Run this ON the device.
#
# Safe to run again: every step first checks whether it is already done and skips it if so.
# A second run on a finished setup asks for no password, installs nothing and changes no version.
set -euo pipefail

VENV_DIR="${VENV_DIR:-$HOME/litert-venv}"
SYSTEM_PACKAGES=(python3-venv python3-pip libopenblas-dev)      # the Lite image ships without venv / pip
PYTHON_PACKAGES=(ai-edge-litert numpy pillow)                   # everything util/pi_identify.py imports

ARCH="$(uname -m)"
if [ "$ARCH" != "aarch64" ]; then
    echo "expected aarch64, got $ARCH (32-bit OS image?)" >&2
    exit 1
fi
echo "[1/5] arch=$ARCH $(python3 --version)"
did=()
skipped=()

# System packages: only the missing ones, and sudo only if there are any
missing=()
for package in "${SYSTEM_PACKAGES[@]}"; do
    dpkg -s "$package" > /dev/null 2>&1 || missing+=("$package")
done
if [ "${#missing[@]}" -gt 0 ]; then
    echo "[2/5] system packages: installing ${missing[*]} (needs sudo)"
    sudo apt-get update
    sudo apt-get install -y "${missing[@]}"
    did+=("installed system packages: ${missing[*]}")
else
    echo "[2/5] system packages: all there (${SYSTEM_PACKAGES[*]}), skipped"
    skipped+=("system packages")
fi

# The environment (a venv avoids the externally-managed-environment error)
if [ -x "$VENV_DIR/bin/python" ]; then
    echo "[3/5] environment: $VENV_DIR exists, kept"
    skipped+=("environment")
else
    echo "[3/5] environment: creating $VENV_DIR"
    python3 -m venv "$VENV_DIR"
    "$VENV_DIR/bin/pip" install --upgrade pip
    did+=("created $VENV_DIR")
fi
PY="$VENV_DIR/bin/python"

# Python packages: only the missing ones; installed ones keep their version
missing=()
for package in "${PYTHON_PACKAGES[@]}"; do
    "$PY" -c "import importlib.metadata as m; m.version('$package')" 2> /dev/null || missing+=("$package")
done
if [ "${#missing[@]}" -gt 0 ]; then
    echo "[4/5] python packages: installing ${missing[*]}"
    "$VENV_DIR/bin/pip" install "${missing[@]}"
    did+=("installed python packages: ${missing[*]}")
else
    echo "[4/5] python packages: all there (${PYTHON_PACKAGES[*]}), skipped"
    skipped+=("python packages")
fi

# Check: every import the benchmark needs, with versions
echo "[5/5] check"
"$PY" - <<'PY'
import importlib.metadata as metadata
from ai_edge_litert.interpreter import Interpreter, OpResolverType   # both are used by notebooks/leaf_litert.py
import numpy
import PIL
for package in ("ai-edge-litert", "numpy", "pillow"):
    print(f"      ok: {package} {metadata.version(package)}")
PY

echo
echo "summary: ${#did[@]} steps done, ${#skipped[@]} skipped"
for item in ${did[@]+"${did[@]}"}; do
    echo "  done:    $item"
done
for item in ${skipped[@]+"${skipped[@]}"}; do
    echo "  skipped: $item (already there)"
done
echo "  python: $PY   (scripts/pi_bench.sh uses it; to use it by hand: source $VENV_DIR/bin/activate)"
