#!/usr/bin/env bash
# The QAT experiment on Pl@ntNet ViT-S, end to end. Separate from scripts/fill_gaps.sh. One stage per machine:
#
#   scripts/sync_helena.sh                 on the laptop, first: sends this script and util/qat_plantnet.py to helena
#   scripts/qat_run.sh helena              ON helena, everything there in one go: train (skipped if the QAT weights
#                                          exist; RETRAIN=1 trains again) -> convert with every quantization setting
#                                          -> score -> pack the default bundles and every file that scores well
#   scripts/qat_run.sh ship                on the laptop: results and bundles from helena, bundles on to the Pis
#   scripts/qat_run.sh bench [options]     ON a Pi: the QAT bundles and their plain counterparts, 3 runs each
#   scripts/qat_run.sh collect             on the laptop: results from the Pis, tables rebuilt
#   scripts/qat_run.sh list                anywhere: which files, bundles and runs exist here
#
# Single steps on helena, to redo one: scripts/qat_run.sh train | convert | score | pack
#   scripts/qat_run.sh requant             ON helena: convert + score again with every quantization setting, no retraining
#   scripts/qat_run.sh pack NAME ...       ON helena: pack these bundles (default: the four below)
# Knob: QUANTS="dyn,int8,int8mse,int8fn,int8msefn,int16" (convert; see util/convert_variants.py)
# Options after `bench`, passed on to scripts/pi_bench.sh: --meter, --cool DEGREES, --gap SECONDS, --repeats N
# Knobs: SKIP="int16" (score: leave these quantizations out).   EPOCHS=5  LR=1e-5 (train).   MIN_RANK5=0.5 (a quantized file at or above this is packed too).
#        FORCE=1 skips the machine check.
#
# Bundles: the QAT model as float32, dynamic range and int8, next to the plain int8 (the broken one) for comparison.
# plantnet_vits and plantnet_vits-dyn are already on the Pis from the main runs.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

BUNDLES=(plantnet_vits-qat plantnet_vits-qat-dyn plantnet_vits-qat-int8 plantnet_vits-int8)
SESSIONS="results/pi/sessions.csv"
PY="$ROOT/venv/bin/python"

usage() {
    sed -n '2,22p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
    exit 1
}

on_machine() {      # on_machine WHAT TEST...: stop unless the test passes or FORCE=1
    local what="$1"
    shift
    if ! "$@" && [ "${FORCE:-0}" != 1 ]; then
        echo "this stage runs $what; this is $(hostname). Run it there, or set FORCE=1." >&2
        exit 1
    fi
}
is_helena() { [ "$(hostname)" = helena ]; }
is_pi() { grep -qi raspberry /proc/device-tree/model 2> /dev/null; }

runs_done() {       # runs_done BUNDLE: main runs in sessions.csv with exit code 0
    [ -f "$SESSIONS" ] || { echo 0; return; }
    awk -F, -v b="$1" 'NR > 1 && $4 == "main" && $6 == b && $11 == 0 { n++ } END { print n + 0 }' "$SESSIONS"
}

need_python() {
    [ -x "$PY" ] || { echo "no Python at $PY: run scripts/helena_upgrade.sh first" >&2; exit 1; }
}

step_train() {
    need_python
    echo "==> train: simulate int8, fine-tune, save weights/vit/plantnet_vits-qat (GPU)"
    "$PY" -u util/qat_plantnet.py train --epochs "${EPOCHS:-5}" --lr "${LR:-1e-5}"
}

step_convert() {
    local quants="${QUANTS:-dyn,int8,int8mse,int8fn,int8msefn,int16}"
    echo "==> convert: Pl@ntNet and its QAT model only, quantizations: $quants (conversion environment)"
    ONLY="plantnet_vits,plantnet_vits-qat" INT8_PRUNED=1 QUANTS="$quants" scripts/helena_convert.sh variants plantnet
}

step_score() {
    need_python
    echo "==> score: the .tflite files through LiteRT on this machine"
    # SKIP="int16": leave these quantizations out (int16 runs many times slower through LiteRT)
    # shellcheck disable=SC2086
    "$PY" -u util/qat_plantnet.py score ${SKIP:+--skip $SKIP}
}

step_pack() {       # step_pack [NAME ...]: these bundles, or the default four
    local names=("$@")
    [ "${#names[@]}" -gt 0 ] || names=("${BUNDLES[@]}")
    echo "==> pack: ${#names[@]} bundles for the Pi (60 members): ${names[*]}"
    scripts/helena_pack.sh "${names[@]}"
}

stage_requant() {   # the quantization settings again, without retraining: convert, then score
    on_machine "on helena" is_helena
    step_convert && step_score
    local code=$?
    echo "summary: requant exit $code; results: results/qat/plantnet_litert.csv"
    echo "next: scripts/qat_run.sh helena does this and packs what works; or pack by name, then ship"
    return "$code"
}

# Files in the score table at or above MIN_RANK5, without the two that are already on the Pis
working() {
    local table="results/qat/plantnet_litert.csv"
    [ -f "$table" ] || return 0
    awk -F, -v min="${MIN_RANK5:-0.5}" 'NR > 1 && $2 + 0 >= min { sub(/\.tflite$/, "", $1); print $1 }' "$table" \
        | grep -vxE 'plantnet_vits|plantnet_vits-dyn'
}

step_pack_all() {   # the default bundles, plus every file that scored well
    local names=("${BUNDLES[@]}") name
    while read -r name; do
        [[ " ${names[*]} " == *" $name "* ]] || names+=("$name")
    done < <(working)
    echo "==> files at or above rank5 ${MIN_RANK5:-0.5} in the score table: $(working | tr '\n' ' ')"
    step_pack "${names[@]}"
}

stage_helena() {
    on_machine "on helena" is_helena
    local started name code failed=() skipped=()
    started="$(date +%s)"
    for name in train convert score pack_all; do
        echo
        echo "######## step: $name   $(date '+%Y-%m-%d %H:%M:%S')"
        if [ "$name" = train ] && [ -f weights/vit/plantnet_vits-qat.pt ] && [ "${RETRAIN:-0}" != 1 ]; then
            echo "==> train: weights/vit/plantnet_vits-qat.pt exists, not retrained (RETRAIN=1 trains again)"
            skipped+=("train")
            continue
        fi
        "step_$name"
        code=$?
        if [ "$code" -ne 0 ]; then
            failed+=("$name (exit $code)")
            # later steps need the earlier ones, except pack and score, which are independent of each other
            [ "$name" = score ] || break
        fi
    done
    echo
    echo "summary: $(( $(date +%s) - started )) s; skipped: ${skipped[*]:-none}; failed steps: ${failed[*]:-none}"
    echo "         score table: results/qat/plantnet_litert.csv; working files: $(working | tr '\n' ' ')"
    echo "         bundles: $(ls -d data/pi/plantnet_vits-qat* data/pi/plantnet_vits-int* 2> /dev/null | wc -l) QAT / integer Pl@ntNet bundles in data/pi/"
    echo "next, on the laptop: scripts/qat_run.sh ship"
    [ "${#failed[@]}" -eq 0 ]
}

stage_ship() {
    local env="$ROOT/scripts/local.env" remote dir
    [ -f "$env" ] && . "$env"
    remote="${REMOTE:-${HELENA_REMOTE:-helena}}"
    dir="${HELENA_DIR:-osr_leaf}"
    echo "[1/3] QAT results from helena -> results/qat/"
    mkdir -p results/qat
    rsync -av --update --progress "$remote:$dir/results/qat/" ./results/qat/ || echo "      no results/qat on helena yet"
    echo "[2/3] bundles and models from helena -> this laptop (scripts/fetch_helena.sh)"
    scripts/fetch_helena.sh --progress || { echo "fetch failed: nothing sent to the Pis" >&2; exit 1; }
    echo "[3/3] code and bundles -> the Pis (scripts/sync.sh)"
    scripts/sync.sh --progress || { echo "sync reported a failure: see above" >&2; exit 1; }
    echo "summary: $(find results/qat -name '*.csv' | wc -l) result files in results/qat/; QAT bundles here:"
    local name
    for name in "${BUNDLES[@]}"; do
        echo "    $name: $([ -f "data/pi/$name/bundle.json" ] && echo packed || echo "not packed")"
    done
    echo "next, on each Pi: scripts/qat_run.sh bench"
}

stage_bench() {
    on_machine "on a Pi" is_pi
    local todo=() name done_runs names=("${BUNDLES[@]}") dir
    for dir in data/pi/plantnet_vits-qat*/ data/pi/plantnet_vits-int*/; do       # and whatever else was packed
        name="$(basename "$dir")"
        [ -f "$dir/bundle.json" ] && [[ " ${names[*]} " != *" $name "* ]] && names+=("$name")
    done
    echo "bundles:"
    for name in "${names[@]}"; do
        done_runs="$(runs_done "$name")"
        if [ ! -d "data/pi/$name" ]; then
            echo "    skip  $name: not in data/pi/ (helena and ship stages first)"
        elif [ "$done_runs" -ge 3 ]; then
            echo "    skip  $name: $done_runs runs already in $SESSIONS"
        else
            echo "    run   $name ($done_runs of 3 runs so far)"
            todo+=("data/pi/$name")
        fi
    done
    if [ "${#todo[@]}" -eq 0 ]; then
        echo "summary: nothing to run"
        return 0
    fi
    echo "scripts/pi_bench.sh main $* (${#todo[@]} bundles; it asks for a session note at the start)"
    scripts/pi_bench.sh main "$@" "${todo[@]}"
    local code=$?
    echo "summary: ${#todo[@]} bundles sent to pi_bench.sh, exit $code"
    echo "next, on the laptop: scripts/qat_run.sh collect"
    return "$code"
}

stage_collect() {
    echo "[1/2] results from the Pis -> this laptop (scripts/fetch_pi.sh)"
    scripts/fetch_pi.sh --progress || { echo "fetch failed" >&2; exit 1; }
    echo "[2/2] tables (util/pi_collect.py)"
    python3 util/pi_collect.py || { echo "pi_collect.py failed" >&2; exit 1; }
    echo "summary: rows for the QAT bundles in results/pi/collected/models.csv:"
    grep -c 'plantnet_vits-qat' results/pi/collected/models.csv || true
    echo "next: section 4 of notebooks/17_qat_plantnet.ipynb reads them"
}

stage_list() {
    local name
    echo "state on $(hostname), in $ROOT"
    echo "    saved QAT weights: $([ -f weights/vit/plantnet_vits-qat.pt ] && echo yes || echo no)"
    for name in "${BUNDLES[@]}"; do
        printf "    %-26s %-12s %-12s main runs here: %s\n" "$name" \
            "$([ -f "weights/$name.tflite" ] && echo "tflite: yes" || echo "tflite: no")" \
            "$([ -f "data/pi/$name/bundle.json" ] && echo packed || echo "not packed")" "$(runs_done "$name")"
    done
    echo "    results/qat/: $(find results/qat -name '*.csv' 2> /dev/null | wc -l) result files"
}

[ "$#" -ge 1 ] || usage
stage="$1"
shift
case "$stage" in
    helena)  stage_helena ;;
    train|convert|score|pack) on_machine "on helena" is_helena; "step_$stage" "$@" ;;
    requant) stage_requant ;;
    ship)    stage_ship ;;
    bench)   stage_bench "$@" ;;
    collect) stage_collect ;;
    list)    stage_list ;;
    *)       usage ;;
esac
