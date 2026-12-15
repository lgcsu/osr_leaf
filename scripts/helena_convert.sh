#!/usr/bin/env bash
# PyTorch -> LiteRT conversion in its OWN environment (venv-convert/), so ai-edge-torch's version pins cannot
# touch the notebook kernel's venv/ again. Run this ON helena:
#
#   scripts/helena_convert.sh setup                 make venv-convert/, install the conversion packages, and register
#                                                it as the Jupyter kernel "Python (osr_leaf convert)"
#   scripts/helena_convert.sh status                what is installed, and which .tflite files exist
#   scripts/helena_convert.sh convert bioclip       BioCLIP image tower      -> weights/bioclip.tflite
#   scripts/helena_convert.sh convert clip          plain CLIP ViT-B/32      -> weights/clip_vit-b-32_openai.tflite
#   scripts/helena_convert.sh convert plantnet      Pl@ntNet (leaf_plantnet.ARCH) -> weights/plantnet_<arch>.tflite
#   scripts/helena_convert.sh convert plantnet cnxt     ... a different architecture
#   scripts/helena_convert.sh variants all          pruned + quantized .tflite of BioCLIP and Pl@ntNet (util/convert_variants.py;
#                                                also: variants bioclip | variants plantnet). Run after section 3 of 16.
#   scripts/helena_convert.sh remove                delete venv-convert/ (the .tflite files stay)
#
# How it fits the notebooks: step B of 07_plantnet / 08_clip calls model_lib.tflite_path(), which returns
# weights/<name>.tflite if that file is already there and only converts if it is not. This script makes the
# file, using the same functions (notebooks/leaf_clip.py, leaf_plantnet.py, leaf_torch.to_litert). After it,
# step B runs in the normal "Python (osr_leaf)" kernel as a cache hit and never imports ai-edge-torch.
#
# Not run yet (written 2026-12-11): leaf_torch.to_litert is itself marked UNVERIFIED, so expect the first
# `convert` to need a fix. A ViT may not convert cleanly; leaf notes suggest trying ConvNeXt (cnxt) for Pl@ntNet.
#
# Knobs (environment variables):
#   TORCH_EXTRA_INDEX   extra wheel index offered to pip next to PyPI. Default: PyTorch's CPU-only builds, because
#                       conversion does not need the GPU and the CPU build skips several GB of CUDA libraries.
#                       Set TORCH_EXTRA_INDEX="" to use PyPI only.
#   PIP_FLAGS           passed to pip install (default empty; "-v" for everything)
#   RECOMPUTE=1         `convert` rebuilds a .tflite that already exists
#   FORCE=1             run even if this machine is not called helena
set -euo pipefail

cd "$(dirname "$0")/.."
PROJECT="$(pwd)"
VENV="$PROJECT/venv-convert"
PY="$VENV/bin/python"
TORCH_EXTRA_INDEX="${TORCH_EXTRA_INDEX-https://download.pytorch.org/whl/cpu}"
PIP_FLAGS="${PIP_FLAGS:-}"

step() { echo; echo "==> $*"; }

# Same checks as helena_upgrade.sh: right folder, right machine, before anything is created
echo "==> project directory: $PROJECT"
for need in requirements-torch.txt requirements-convert.txt notebooks/leaf_torch.py; do
    [ -e "$PROJECT/$need" ] || { echo "missing $need: sync from the laptop first (scripts/sync_helena.sh). Nothing was changed." >&2; exit 1; }
done
[ "$(basename "$PROJECT")" = "osr_leaf" ] || { echo "folder is named $(basename "$PROJECT"), expected osr_leaf. Nothing was changed." >&2; exit 1; }
if [ "$(hostname)" != "helena" ] && [ "${FORCE:-0}" != 1 ]; then
    echo "this is $(hostname), not helena. Run it there, or set FORCE=1." >&2
    exit 1
fi

need_venv() {
    [ -x "$PY" ] || { echo "no venv-convert yet: scripts/helena_convert.sh setup" >&2; exit 1; }
}

show_versions() {
    "$PY" - <<'PYEOF'
import importlib
for pip_name, mod in [("torch", "torch"), ("torchvision", "torchvision"), ("litert-torch", "litert_torch"),
                      ("ai-edge-litert", "ai_edge_litert"), ("open_clip_torch", "open_clip"),
                      ("huggingface_hub", "huggingface_hub"), ("numpy", "numpy"), ("pillow", "PIL"),
                      ("typing_extensions", "typing_extensions")]:
    try:
        m = importlib.import_module(mod)
        print(f"    [ok]   {pip_name:18s} {getattr(m, '__version__', 'no __version__')}")
    except Exception as e:                                  # report every package, do not stop at the first
        print(f"    [FAIL] {pip_name:18s} {type(e).__name__}: {e}")
PYEOF
}

list_tflite() {
    if compgen -G "$PROJECT/weights/*.tflite" >/dev/null; then
        for f in "$PROJECT"/weights/*.tflite; do
            printf '    %-40s %8s  %s\n' "$(basename "$f")" "$(du -h "$f" | cut -f1)" "$(date -r "$f" '+%Y-%m-%d %H:%M')"
        done
    else
        echo "    none yet in $PROJECT/weights/"
    fi
}

cmd_setup() {
    step "1. venv-convert"
    if [ -x "$PY" ]; then
        echo "    exists: $("$PY" --version 2>&1)"
    else
        echo "    \$ python3 -m venv $VENV"
        python3 -m venv "$VENV"
    fi
    "$PY" -m pip install $PIP_FLAGS --upgrade pip

    step "2. packages, in ONE pip run so the resolver picks a torch that ai-edge-torch accepts"
    local index=()
    if [ -n "$TORCH_EXTRA_INDEX" ]; then
        index=(--extra-index-url "$TORCH_EXTRA_INDEX")
        echo "    extra index: $TORCH_EXTRA_INDEX"
    fi
    echo "    from: requirements-torch.txt, requirements-convert.txt, plus numpy pandas pillow ai-edge-litert ipykernel"
    # numpy / pandas / pillow / ai-edge-litert: what the leaf modules and the check after conversion import.
    # ipykernel in the SAME pip run, so it gets versions that agree with ai-edge-torch's pins.
    # shellcheck disable=SC2086
    "$PY" -m pip install $PIP_FLAGS "${index[@]}" \
        -r requirements-torch.txt -r requirements-convert.txt numpy pandas pillow ai-edge-litert ipykernel

    step "3. import checks"
    show_versions
    "$PY" -m pip check 2>&1 | sed 's/^/    /' || true

    step "4. Jupyter kernel: Python (osr_leaf convert)"
    # Same shape as the main kernel (helena_upgrade.sh): starts in notebooks/, absolute paths only
    local kernel_dir="$HOME/.local/share/jupyter/kernels/osr_leaf_convert"
    mkdir -p "$kernel_dir"
    cat > "$kernel_dir/kernel.json" <<EOF
{
  "argv": [
    "/bin/bash", "-c",
    "cd $PROJECT/notebooks && exec $PY -m ipykernel_launcher -f \"\$0\"",
    "{connection_file}"
  ],
  "display_name": "Python (osr_leaf convert)",
  "language": "python",
  "env": { "PYTHONPATH": "$PROJECT" }
}
EOF
    sed 's/^/    | /' "$kernel_dir/kernel.json"
    "$PY" -c "import ipykernel; print('    ipykernel', ipykernel.__version__, 'imports')" || echo "    [FAIL] ipykernel does not import here"

    step "5. summary"
    echo "    venv-convert: $(du -sh "$VENV" | cut -f1)"
    echo "    kernel: reload the kernel list in Jupyter, pick \"Python (osr_leaf convert)\" for step B of 07 / 08"
    echo "    next: scripts/helena_convert.sh convert bioclip"
}

cmd_status() {
    step "venv-convert"
    if [ -x "$PY" ]; then
        echo "    $VENV  ($(du -sh "$VENV" | cut -f1))"
        show_versions
    else
        echo "    not created yet: scripts/helena_convert.sh setup"
    fi
    step "converted models"
    list_tflite
}

cmd_convert() {
    [ $# -ge 1 ] || { echo "usage: scripts/helena_convert.sh convert bioclip|clip|plantnet [arch]" >&2; exit 1; }
    need_venv
    step "converting: $*   (RECOMPUTE=${RECOMPUTE:-0})"
    # Runs from notebooks/ so the leaf_* modules import exactly as they do in the kernel
    (cd "$PROJECT/notebooks" && RECOMPUTE="${RECOMPUTE:-0}" "$PY" - "$@" <<'PYEOF'
import os
import sys
import time

which, extra = sys.argv[1], sys.argv[2:]
recompute = os.environ.get("RECOMPUTE") == "1"
t0 = time.time()

print(f"    [1/3] loading the leaf module for {which}")
if which in ("bioclip", "clip"):
    import leaf_clip as m
    model, pretrained = (m.MODEL, m.PRETRAINED) if which == "bioclip" else m.GENERIC
    print(f"          open_clip model: {model}  pretrained: {pretrained}")
    target = m.lc.WEIGHTS_DIR / f"{m.name(model, pretrained)}.tflite"
    convert = lambda: m.tflite_path(model, pretrained, recompute)
elif which == "plantnet":
    import leaf_plantnet as m
    arch = extra[0] if extra else m.ARCH
    print(f"          architecture: {arch}  checkpoint: {m.checkpoint_path(arch)}")
    target = m.lc.WEIGHTS_DIR / f"plantnet_{arch}.tflite"
    convert = lambda: m.tflite_path(arch, recompute)
else:
    sys.exit(f"unknown model {which!r}: use bioclip, clip or plantnet")

if target.exists() and not recompute:
    print(f"    [2/3] {target.name} already exists: nothing to convert (RECOMPUTE=1 to rebuild)")
else:
    print(f"    [2/3] converting -> {target}  (downloads the weights first if they are not cached)")
path = convert()
print(f"          {path}  {path.stat().st_size / 1e6:.1f} MB   {time.time() - t0:.0f} s")

print("    [3/3] opening it with LiteRT: input and output tensors")
import leaf_litert as ll
ll.describe(path)       # prints the tensors itself
PYEOF
    )
    step "converted models"
    list_tflite
    echo "    next: run step B of the notebook in the normal kernel; it will find this file and skip conversion"
}

cmd_variants() {
    need_venv
    [ -e "$PROJECT/util/convert_variants.py" ] || { echo "missing util/convert_variants.py: sync from the laptop first" >&2; exit 1; }
    step "pruned + quantized variants: ${*:-all}   (RECOMPUTE=${RECOMPUTE:-0} QUANTS=${QUANTS:-dyn,int8} CALIBRATION=${CALIBRATION:-100})"
    # Runs from notebooks/ like `convert`, unbuffered so each step shows as it happens
    (cd "$PROJECT/notebooks" && "$PY" -u "$PROJECT/util/convert_variants.py" "$@")
    step "converted models"
    list_tflite
}

cmd_remove() {
    if [ -d "$VENV" ]; then
        step "removing $VENV ($(du -sh "$VENV" | cut -f1))"
        rm -rf "$VENV" "$HOME/.local/share/jupyter/kernels/osr_leaf_convert"
        echo "    removed. The .tflite files in weights/ are untouched."
    else
        step "no venv-convert to remove"
    fi
}

case "${1:-}" in
    setup)   cmd_setup ;;
    status)  cmd_status ;;
    convert) shift; cmd_convert "$@" ;;
    variants) shift; cmd_variants "$@" ;;
    remove)  cmd_remove ;;
    *)       sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'; exit 1 ;;
esac
