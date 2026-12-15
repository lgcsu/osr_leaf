#!/usr/bin/env bash
# Bring the osr_leaf environment on helena up to date. Run this ON helena, from anywhere:
#
#   <project>/scripts/helena_upgrade.sh -n     dry run: print every step, change nothing
#   <project>/scripts/helena_upgrade.sh        do it
#
# What it does, in order:
#   1. prints the machine state (disk, GPU, python)
#   2. makes venv/ if it is missing, upgrades pip
#   3. installs / upgrades every package in requirements.txt, then requirements-torch.txt, ONE AT A TIME,
#      so a package with no wheel for this Python does not take the rest down with it
#   4. imports each package and prints its version, and asks PyTorch and TensorFlow whether they see the GPU
#   5. writes the "Python (osr_leaf)" Jupyter kernelspec
#   6. prints a table: package, install result, import result
#
# Safe to re-run: pip skips what is already current, and the kernelspec is simply rewritten.
# The PyTorch packages go in last on purpose. PyTorch and TensorFlow each pin their own CUDA libraries; if
# the pins clash, the last install wins, and the first baselines (07 Pl@ntNet, 08 BioCLIP) need PyTorch.
#
# Knobs (environment variables):
#   PIP_FLAGS="-v"     passed to every pip install (default -v; set PIP_FLAGS="" for quieter output)
#   SKIP_TF=1          leave out tensorflow / keras (only 04 and 05 need them)
#   CONVERT=1          also install requirements-convert.txt (ai-edge-torch). Off by default: it downgrades torch
#                      and typing-extensions, which broke ipykernel on 2026-12-11. Without it, an ai-edge-torch
#                      already in the venv is REMOVED so it cannot pull those versions back.
#   TORCH_INDEX=URL    wheel index for torch and torchvision. Default: https://download.pytorch.org/whl/cu126
#                      (CUDA 12.6 build, the one that works with helena's driver; confirmed 2026-12-12).
#                      TORCH_INDEX="" uses PyPI's default build instead. An installed build is only replaced
#                      when its +cuNNN tag differs from the index, so a normal re-run does not download it again.
#                      Why not PyPI: its default build targets a newer CUDA than the GPU driver supports:
#                      torch then imports fine but torch.cuda.is_available() is False (seen 2026-12-11:
#                      torch 2.14.1+cu130 on driver 550, which only goes up to CUDA 12.4).
#   FORCE=1            run even if this machine is not called helena
set -uo pipefail          # not -e: one failed package must not stop the others

cd "$(dirname "$0")/.."   # project root
PROJECT="$(pwd)"

DRY=0
[ "${1:-}" = "-n" ] && DRY=1
PIP_FLAGS="${PIP_FLAGS--v}"
SKIP_TF="${SKIP_TF:-0}"
TORCH_INDEX="${TORCH_INDEX-https://download.pytorch.org/whl/cu126}"   # unset -> cu126; set but empty -> PyPI
CONVERT="${CONVERT:-0}"

# Right directory? The script finds the project from its own location (not from where it was called),
# so check that location really is the osr_leaf project before creating or changing anything in it.
echo "==> project directory: $PROJECT   (called from: $OLDPWD)"
missing=()
for need in requirements.txt requirements-torch.txt notebooks/leaf_data.py; do
    [ -e "$PROJECT/$need" ] || missing+=("$need")
done
if [ "$(basename "$PROJECT")" != "osr_leaf" ] || [ "${#missing[@]}" -gt 0 ]; then
    echo "this does not look like the osr_leaf project:" >&2
    [ "$(basename "$PROJECT")" != "osr_leaf" ] && echo "    folder is named $(basename "$PROJECT"), expected osr_leaf" >&2
    [ "${#missing[@]}" -gt 0 ] && echo "    missing: ${missing[*]}  (sync from the laptop first: scripts/sync_helena.sh)" >&2
    echo "nothing was changed." >&2
    exit 1
fi
echo "    ok: requirements.txt, requirements-torch.txt and notebooks/leaf_data.py are here"

if [ "$(hostname)" != "helena" ] && [ "${FORCE:-0}" != 1 ]; then
    echo "this is $(hostname), not helena. Run it there, or set FORCE=1." >&2
    exit 1
fi

# run CMD...: print the command, and run it unless this is a dry run
run() {
    echo "    \$ $*"
    [ "$DRY" = 1 ] && return 0
    "$@"
}

step() { echo; echo "==> $*"; }

PY="$PROJECT/venv/bin/python"

# pip name -> module to import for the check
declare -A MODULE=(
    [ipykernel]=ipykernel [numpy]=numpy [pandas]=pandas [matplotlib]=matplotlib [pillow]=PIL
    [ai-edge-litert]=ai_edge_litert ["tensorflow[and-cuda]"]=tensorflow [keras]=keras
    [torch]=torch [torchvision]=torchvision [open_clip_torch]=open_clip
    [huggingface_hub]=huggingface_hub [ai-edge-torch]=ai_edge_torch [typing_extensions]=typing_extensions [transformers]=transformers
)

# The package names in a requirements file: comments and blank lines dropped
packages_in() {
    sed -e 's/#.*//' -e 's/[[:space:]]*$//' -e 's/^[[:space:]]*//' "$1" | grep -v '^$'
}

step "1. machine"
[ "$DRY" = 1 ] && echo "    DRY RUN: nothing will be changed"
echo "    host:    $(hostname)"
echo "    project: $PROJECT"
echo "    python:  $(python3 --version 2>&1)"
df -h "$PROJECT" | sed 's/^/    /'
if command -v nvidia-smi >/dev/null; then
    nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv | sed 's/^/    /'
else
    echo "    nvidia-smi not found"
fi

step "2. venv and pip"
if [ -x "$PY" ]; then
    echo "    venv exists: $("$PY" --version 2>&1)"
else
    echo "    no venv yet"
    run python3 -m venv "$PROJECT/venv"
fi
# shellcheck disable=SC2086
run "$PY" -m pip install $PIP_FLAGS --upgrade pip

step "3. packages (one at a time)"
ORDER=()
declare -A INSTALL=() IMPORT=()
REQ_FILES=(requirements.txt requirements-torch.txt)
if [ "$CONVERT" = 1 ]; then
    REQ_FILES+=(requirements-convert.txt)
elif [ -x "$PY" ] && "$PY" -m pip show ai-edge-torch >/dev/null 2>&1; then
    echo "    [remove] ai-edge-torch is installed and CONVERT is not 1: removing it (it pins older torch / typing-extensions)"
    run "$PY" -m pip uninstall --yes ai-edge-torch
fi
for req in "${REQ_FILES[@]}"; do
    if [ ! -f "$req" ]; then
        echo "    missing $req: sync from the laptop first (scripts/sync_helena.sh)" >&2
        continue
    fi
    echo "    --- $req"
    while IFS= read -r pkg; do
        ORDER+=("$pkg")
        if [ "$SKIP_TF" = 1 ] && { [ "$pkg" = "tensorflow[and-cuda]" ] || [ "$pkg" = "keras" ]; }; then
            echo "    [skip] $pkg (SKIP_TF=1)"
            INSTALL[$pkg]="skipped"
            continue
        fi
        echo "    [install] $pkg"
        extra=()
        if [ -n "$TORCH_INDEX" ] && { [ "$pkg" = "torch" ] || [ "$pkg" = "torchvision" ]; }; then
            want="${TORCH_INDEX##*/}"                      # cu126
            have=""
            [ -x "$PY" ] && have="$("$PY" -m pip show "$pkg" 2>/dev/null | sed -n 's/^Version: *//p')"
            extra=(--index-url "$TORCH_INDEX")
            if [ -n "$have" ] && [ "${have##*+}" = "$want" ]; then
                echo "    (from $TORCH_INDEX; installed $have is already a $want build: upgrade only if newer)"
            else
                # pip would otherwise keep an already-installed build from another index
                extra+=(--force-reinstall)
                echo "    (from $TORCH_INDEX; installed: ${have:-none} -> replacing with a $want build)"
            fi
        fi
        # shellcheck disable=SC2086
        if run "$PY" -m pip install $PIP_FLAGS --upgrade "${extra[@]}" "$pkg"; then
            INSTALL[$pkg]="ok"
        else
            INSTALL[$pkg]="FAILED"
            echo "    [FAILED] $pkg: carrying on with the rest" >&2
        fi
    done < <(packages_in "$req")
done

step "3b. settle shared dependencies"
# A wheel index or an older package can leave typing-extensions behind what jupyter-client needs, and then
# `import ipykernel` dies with: _TypedDictMeta.__new__() got an unexpected keyword argument 'extra_items'.
# Nothing here pins an upper bound on it, so take the newest from PyPI last.
echo "    [install] typing_extensions (newest, from PyPI)"
# shellcheck disable=SC2086
run "$PY" -m pip install $PIP_FLAGS --upgrade --index-url https://pypi.org/simple typing_extensions

step "4. import checks"
for pkg in "${ORDER[@]}"; do
    mod="${MODULE[$pkg]:-}"
    if [ -z "$mod" ]; then
        IMPORT[$pkg]="no check"
        echo "    [?]    $pkg: no import name known, add it to MODULE in this script"
        continue
    fi
    if [ "$DRY" = 1 ]; then
        IMPORT[$pkg]="dry run"
        echo "    \$ $PY -c 'import $mod'"
        continue
    fi
    if out=$("$PY" -c "import $mod as m; print(getattr(m, '__version__', 'no __version__'))" 2>&1); then
        IMPORT[$pkg]="ok $(echo "$out" | tail -n 1)"
        echo "    [ok]   $pkg -> import $mod: $(echo "$out" | tail -n 1)"
    else
        IMPORT[$pkg]="FAILED"
        echo "    [FAIL] $pkg -> import $mod: $(echo "$out" | tail -n 1)"
        # the last line names the error; the lines above it name the file and package it came from
        echo "$out" | tail -n 12 | sed 's/^/        | /'
    fi
done

echo "    --- GPU as the frameworks see it"
if [ "$DRY" = 1 ]; then
    echo "    (skipped in a dry run)"
else
    "$PY" -c "import torch; print('    torch     ', torch.__version__, '| built for CUDA', torch.version.cuda, '| cuda available:', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no device')" 2>&1 | tail -n 1
    driver_cuda=$(nvidia-smi 2>/dev/null | sed -n 's/.*CUDA Version: *\([0-9.]*\).*/\1/p' | head -n 1)
    echo "    driver supports CUDA up to: ${driver_cuda:-unknown}"
    if ! "$PY" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
        echo "    !! PyTorch cannot use the GPU. Its build (above) must not be newer than the driver's CUDA."
        echo "    !! Wheel index used: ${TORCH_INDEX:-PyPI default}. Try another, e.g."
        echo "    !!   TORCH_INDEX=https://download.pytorch.org/whl/cu124 $0"
        echo "    !! (it will still run on the CPU meanwhile, just slower)"
    fi
    if [ "$SKIP_TF" != 1 ]; then
        "$PY" -c "import tensorflow as tf; print('    tensorflow', tf.__version__, '| GPUs:', tf.config.list_physical_devices('GPU'))" 2>&1 | tail -n 1
    fi
fi

echo "    --- pip check (packages whose stated requirements are not met)"
if [ "$DRY" = 1 ]; then
    echo "    \$ $PY -m pip check"
else
    "$PY" -m pip check 2>&1 | sed 's/^/    /'
fi

step "5. Jupyter kernelspec"
KERNEL_DIR="$HOME/.local/share/jupyter/kernels/osr_leaf"
echo "    $KERNEL_DIR/kernel.json"
# The kernel starts in notebooks/ (the notebooks find the project root with Path.cwd().parent).
# Absolute paths only: JSON does not expand ~.
if [ "$DRY" = 0 ]; then
    mkdir -p "$KERNEL_DIR"
    cat > "$KERNEL_DIR/kernel.json" <<EOF
{
  "argv": [
    "/bin/bash", "-c",
    "cd $PROJECT/notebooks && exec ../venv/bin/python -m ipykernel_launcher -f \"\$0\"",
    "{connection_file}"
  ],
  "display_name": "Python (osr_leaf)",
  "language": "python",
  "env": { "PYTHONPATH": "$PROJECT" }
}
EOF
    sed 's/^/    | /' "$KERNEL_DIR/kernel.json"
    echo "    written. Restart the Jupyter server (or reload the kernel list) to see it."
else
    echo "    (would be written)"
fi

step "6. summary"
printf '    %-24s %-10s %s\n' "package" "install" "import"
failed=0
for pkg in "${ORDER[@]}"; do
    printf '    %-24s %-10s %s\n' "$pkg" "${INSTALL[$pkg]:-?}" "${IMPORT[$pkg]:-?}"
    [ "${INSTALL[$pkg]:-}" = "FAILED" ] && failed=$((failed + 1))
    [ "${IMPORT[$pkg]:-}" = "FAILED" ] && failed=$((failed + 1))
done
[ -f util/stage-data.sh ] && echo "    note: util/stage-data.sh is obsolete (the notebooks read data/labeled/ directly); it can be deleted"
if [ "$DRY" = 1 ]; then
    echo "    DRY RUN: nothing was changed"
elif [ "$failed" -gt 0 ]; then
    echo "    $failed failure(s) above. 01 needs numpy pandas matplotlib pillow ipykernel; 07 / 08 add torch, torchvision,"
    echo "    open_clip_torch, huggingface_hub; ai-edge-* are only for LiteRT conversion; tensorflow / keras only for 04, 05."
    exit 1
else
    echo "    all installed and importable"
fi
exit 0
