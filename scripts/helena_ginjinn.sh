#!/usr/bin/env bash
# GinJinn2 plant detector in its OWN conda environment ("gj"). Run this ON helena.
# It is the second boxer of notebooks/09_auto_boxes.ipynb, which reads the predictions this writes.
#
#   scripts/helena_ginjinn.sh all         everything below, in order, skipping what is already done
#
#   scripts/helena_ginjinn.sh stage       write the training split and the photos to box
#   scripts/helena_ginjinn.sh setup       create the gj environment and install GinJinn2
#   scripts/helena_ginjinn.sh train       make the project (first time) and train
#   scripts/helena_ginjinn.sh predict     box every staged photo -> data/ginjinn/predictions/
#
#   scripts/helena_ginjinn.sh status      environment, GPU, dataset, project, predictions
#   scripts/helena_ginjinn.sh evaluate    GinJinn2's own grade on the held-out day -> leaf_project/evaluation.csv
#   scripts/helena_ginjinn.sh remove      delete the gj environment (data and weights stay)
#
# Whole flow:  scripts/sync_helena.sh (laptop)  ->  scripts/helena_ginjinn.sh all (here)  ->  run 09_auto_boxes
#
# Folders, all under data/ginjinn/:
#   dataset_split/{train,val,test}/    images/ + annotations.json, written by `stage`
#   all_images/                        photos to box, written by `stage`
#   leaf_project/                      GinJinn2's project; weights in outputs/model_final.pth
#   predictions/                       what `predict` writes
#
# Flags below were checked against the GinJinn2 docs and argument parsers on 2026-12-13. Never run here yet.
#
# Knobs (environment variables):
#   CUDA=11.0        cudatoolkit version. The channel has builds for 9.2, 10.1, 10.2 and 11.0 only (seen in the
#                    solver output, 2026-12-13); 11.0 is the newest and the only one an RTX 3060 can use.
#   PYTHON=3.8       the version the docs install with
#   TEMPLATE=faster_rcnn_R_50_FPN_3x.yaml     model template (`ginjinn new -h` lists them)
#   ITERS=3000       training iterations (the template's own default is 5000, at batch size 1)
#   THRESHOLD=0.3    lowest score `predict` keeps. Its default is 0.8; the notebook picks its own cut later.
#   RETRAIN=1        `all` trains again even if weights exist
#   FORCE=1          run even if this machine is not called helena
set -euo pipefail

cd "$(dirname "$0")/.."
PROJECT="$(pwd)"
GJ="$PROJECT/data/ginjinn"
ENV_NAME=gj
CUDA="${CUDA:-11.0}"
PYTHON="${PYTHON:-3.8}"
TEMPLATE="${TEMPLATE:-faster_rcnn_R_50_FPN_3x.yaml}"
ITERS="${ITERS:-3000}"
THRESHOLD="${THRESHOLD:-0.3}"

step() { echo; echo "==> $*"; }
die() { echo "$*" >&2; exit 1; }

echo "==> project directory: $PROJECT"
[ "$(basename "$PROJECT")" = "osr_leaf" ] || die "folder is named $(basename "$PROJECT"), expected osr_leaf. Nothing was changed."
if [ "$(hostname)" != "helena" ] && [ "${FORCE:-0}" != 1 ]; then
    die "this is $(hostname), not helena. Run it there, or set FORCE=1."
fi

# mamba or conda: from the PATH, else straight from ~/miniforge3 (so `mamba init` is not needed)
CONDA="$(command -v mamba || command -v conda || true)"
for c in "$HOME/miniforge3/bin/mamba" "$HOME/miniforge3/bin/conda"; do
    [ -z "$CONDA" ] && [ -x "$c" ] && CONDA="$c"
done
need_conda() {
    [ -n "$CONDA" ] && return
    cat >&2 <<'EOF'
no mamba or conda on this machine. Install Miniforge into ~/miniforge3, then run setup again:
    wget https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
    bash Miniforge3-Linux-x86_64.sh -b -p ~/miniforge3
-b installs without questions and leaves ~/.bashrc alone, so the notebook kernel's venv is not affected.
EOF
    exit 1
}
have_env() { [ -n "$CONDA" ] && "$CONDA" env list | awk '{print $1}' | grep -qx "$ENV_NAME"; }
# The environment can exist without GinJinn2 in it, if the install step failed
have_ginjinn() { have_env && [ -x "$(env_prefix)/bin/ginjinn" ]; }
need_env() {
    need_conda
    have_env || die "no $ENV_NAME environment yet: scripts/helena_ginjinn.sh setup"
    have_ginjinn || die "the $ENV_NAME environment exists but GinJinn2 is not installed in it: scripts/helena_ginjinn.sh setup, and read its step 2 output"
}
# Run one command inside the environment, by putting its bin/ first. Not `mamba run`: its flags differ
# between mamba and conda versions (mamba 2 rejects --no-capture-output).
env_prefix() { "$CONDA" env list | awk -v n="$ENV_NAME" '$1 == n {print $NF}'; }
gj() {
    local prefix; prefix="$(env_prefix)"
    [ -x "$prefix/bin/python" ] || die "cannot find the $ENV_NAME environment's folder (got: '$prefix')"
    PATH="$prefix/bin:$PATH" CONDA_PREFIX="$prefix" "$@"
}
# PyTorch sees the GPU, and torchvision's own GPU code runs (a CPU-only torchvision fails the second line)
gpu_check() {
    gj python - <<'PYEOF'
import torch, torchvision
print("    torch", torch.__version__, "| torchvision", torchvision.__version__, "| GPU usable:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("    card:", torch.cuda.get_device_name(0))
    boxes = torch.tensor([[0.0, 0.0, 1.0, 1.0]]).cuda()
    torchvision.ops.nms(boxes, torch.tensor([1.0]).cuda(), 0.5)
    print("    torchvision GPU ops: ok")
PYEOF
}
count() { find "$1" -type f -name '*.jpg' 2>/dev/null | wc -l; }

cmd_stage() {
    step "stage: training split + photos to box (uses the notebook kernel's venv)"
    [ -x "$PROJECT/venv/bin/python" ] || die "no venv/ here: scripts/helena_upgrade.sh first"
    (cd "$PROJECT/notebooks" && "$PROJECT/venv/bin/python" -c "import leaf_boxer as lb; lb.stage_ginjinn()")
}

cmd_all() {
    echo; echo "######## 1/4 stage"
    cmd_stage
    echo; echo "######## 2/4 setup"
    if have_ginjinn; then echo "    GinJinn2 is installed: skipped"; else cmd_setup; fi
    echo; echo "######## 3/4 train"
    if [ -f "$GJ/leaf_project/outputs/model_final.pth" ] && [ "${RETRAIN:-0}" != 1 ]; then
        echo "    weights exist: skipped (RETRAIN=1 to train again)"
    else
        (cmd_train)
    fi
    echo; echo "######## 4/4 predict"
    (cmd_predict)
    echo
    echo "==> all done. Next: run 09_auto_boxes top to bottom; it picks the predictions up by itself."
}

cmd_setup() {
    need_conda
    step "1. environment $ENV_NAME (python $PYTHON)"
    if have_env; then
        echo "    exists: kept"
    else
        "$CONDA" create -y -n "$ENV_NAME" "python=$PYTHON"
    fi
    step "2. install ginjinn2 with cudatoolkit $CUDA (several GB)"
    # mkl is held below 2024.1: newer ones dropped a symbol this old PyTorch needs
    # (ImportError: undefined symbol iJIT_IsProfilingActive)
    # torchvision is asked for by its GPU build: left alone, the solver picks the CPU-only one, and training
    # dies on its first step (Could not run 'torchvision::nms' ... from the 'CUDA' backend)
    "$CONDA" install -y -n "$ENV_NAME" -c agoberprieler -c pytorch -c conda-forge \
        "cudatoolkit=$CUDA" ginjinn2 "mkl<2024.1" "torchvision=*=*cu${CUDA//./}*"
    step "3. check"
    have_ginjinn || die "GinJinn2 did not install (no ginjinn program in the environment). The error is in step 2 above.
List the builds the channel offers:  $CONDA search -c agoberprieler ginjinn2"
    gj ginjinn -h | head -5
    gpu_check
    echo
    echo "==> summary: environment ready. 'GPU usable: False' means this CUDA build does not fit the card:"
    echo "    11.0 is the newest build the channel has, so there is no newer one to try. List them: $CONDA search -c agoberprieler ginjinn2"
}

cmd_status() {
    step "environment"
    if have_env; then
        echo "    folder: $(env_prefix)"
        echo "    ginjinn program: $(have_ginjinn && echo present || echo MISSING, the install did not finish)"
        gpu_check || echo "    ^ the environment is not usable yet"
    else
        echo "    no $ENV_NAME environment (scripts/helena_ginjinn.sh setup)"
    fi
    step "data under $GJ"
    for part in train val test; do
        echo "    dataset_split/$part: $(count "$GJ/dataset_split/$part/images") images, annotations.json $([ -f "$GJ/dataset_split/$part/annotations.json" ] && echo present || echo MISSING)"
    done
    echo "    all_images: $(count "$GJ/all_images") images to box"
    echo "    project: $([ -d "$GJ/leaf_project" ] && echo present || echo none)   final weights: $([ -f "$GJ/leaf_project/outputs/model_final.pth" ] && echo present || echo none)"
    echo "    predictions: $(find "$GJ/predictions" -maxdepth 1 -name '*.json' 2>/dev/null | tr '\n' ' ')"
}

cmd_train() {
    need_env
    [ -f "$GJ/dataset_split/train/annotations.json" ] || die "no dataset yet: scripts/helena_ginjinn.sh stage"
    cd "$GJ"
    if [ -d leaf_project ]; then
        step "1. project leaf_project exists: kept (delete the folder to start over)"
    else
        step "1. new project from $TEMPLATE"
        gj ginjinn new leaf_project -t "$TEMPLATE" -d dataset_split
    fi
    step "2. train, $ITERS iterations (progress: $GJ/leaf_project/outputs/metrics.pdf)"
    local started=$SECONDS
    gj ginjinn train leaf_project -n "$ITERS"
    echo "$(date -Is) iterations=$ITERS seconds=$((SECONDS - started))" | tee -a "$GJ/train_time.txt"
    echo
    echo "==> summary: weights at $GJ/leaf_project/outputs/model_final.pth. Next: scripts/helena_ginjinn.sh predict"
}

cmd_evaluate() {
    need_env
    cd "$GJ"
    step "evaluate on dataset_split/test (the held-out day)"
    gj ginjinn evaluate leaf_project
    echo "==> summary:"; cat leaf_project/evaluation.csv
}

cmd_predict() {
    need_env
    [ -f "$GJ/leaf_project/outputs/model_final.pth" ] || die "no trained weights yet: scripts/helena_ginjinn.sh train"
    cd "$GJ"
    step "predict on $(count all_images) images, keeping boxes scored $THRESHOLD or more"
    # -s writes each box's score into the COCO file; the notebook needs it
    gj ginjinn predict leaf_project -i all_images -o predictions -t "$THRESHOLD" -s
    echo
    echo "==> summary: files in $GJ/predictions:"
    ls -la predictions
    echo "    next: run 09_auto_boxes top to bottom"
}

cmd_remove() {
    need_conda
    step "removing environment $ENV_NAME (data/ginjinn/ is kept)"
    "$CONDA" env remove -y -n "$ENV_NAME"
}

case "${1:-}" in
    all)      cmd_all ;;
    stage)    cmd_stage ;;
    setup)    cmd_setup ;;
    status)   cmd_status ;;
    train)    cmd_train ;;
    evaluate) cmd_evaluate ;;
    predict)  cmd_predict ;;
    remove)   cmd_remove ;;
    *)        sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'; exit 1 ;;
esac
