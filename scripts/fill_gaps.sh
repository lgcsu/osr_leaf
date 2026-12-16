#!/usr/bin/env bash
# Fill the gaps in the on-device grid with variants whose .tflite already exists. One script, one stage per machine:
#
#   scripts/fill_gaps.sh list                 anywhere: the sets, and what is converted / packed / already run
#   scripts/sync_helena.sh                    on the laptop, first: sends this script to helena
#   scripts/fill_gaps.sh pack                 ON helena: pack the new bundles and the full-gallery (+crops) bundles
#   scripts/fill_gaps.sh ship                 on the laptop: fetch the bundles from helena, send them to the Pis
#   scripts/fill_gaps.sh bench [PART ...]     ON a Pi: run what has not been run yet. Parts (default: all four):
#                                                 main     the new variants, 60 members, 3 runs each
#                                                 full     the +crops bundles, 91 members, 3 runs each
#                                                 threads  1 / 2 / 4 threads, one variant per feature extractor
#                                                 mixed    detectors on the mixed photos (data/pi_mixed/)
#   scripts/fill_gaps.sh collect              on the laptop: fetch the results from the Pis, rebuild the tables
#
# Options after `bench`, passed on to scripts/pi_bench.sh: --meter, --cool DEGREES, --gap SECONDS, --repeats N
# Knobs: MORE=1 adds the sparsity, early-exit and broken-int8 variants to every stage.   FORCE=1 skips the machine check.
#
# A bundle counts as run when results/pi/sessions.csv has enough rows for it with exit code 0, so `bench` can be
# stopped and started again. Power (W, J) needs the meter: --meter, or a video of it as before.
# Not covered, because no model file exists: fine-tuned Pl@ntNet depth pruning, channel pruning + quantization, CLIP.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# New 60-member bundles: pruning without quantization, the missing pruning levels, the missing int8
NEW=(
    bioclip-drop2ft bioclip-drop4ft bioclip-drop6ft
    plantnet_vits-drop2 plantnet_vits-drop4 plantnet_vits-drop6 plantnet_vits-drop4-dyn
    efficientnet_b0-chan25 efficientnet_b0-chan50ft efficientnet_b0-chan75ft
    mobilenet_v3_small-int8 mobilenet_v3_small-w075
)
MORE_SET=(
    bioclip-sparse50ft-dyn plantnet_vits-sparse50ft-dyn efficientnet_b0-sparse50ft mobilenet_v3_small-sparse50ft
    efficientnet_b0-cut1of5 efficientnet_b0-cut2of5 efficientnet_b0-cut3of5 efficientnet_b0-cut4of5 efficientnet_b0-cut5of5
    mobilenet_v3_small-cut1of4 mobilenet_v3_small-cut2of4 mobilenet_v3_small-cut3of4 mobilenet_v3_small-cut4of4
    bioclip-int8 plantnet_vits-int8
)
[ "${MORE:-0}" = 1 ] && NEW+=("${MORE_SET[@]}")

# Full gallery (91 members): the 12 timed variants that only ran at 60 members; packed as <name>+crops
FULL=(
    bioclip bioclip-drop2ft-dyn bioclip-drop4ft-dyn bioclip-drop6ft-dyn
    plantnet_vits plantnet_vits-drop2-dyn plantnet_vits-drop6-dyn
    efficientnet_b0-chan25ft efficientnet_b0-dyn efficientnet_b0-int8
    mobilenet_v3_small-dyn mobilenet_v3_small-minimal
)
# Thread sweep: one variant per feature extractor
THREADS=(bioclip-dyn plantnet_vits-dyn efficientnet_b0 mobilenet_v3_small)

SESSIONS="results/pi/sessions.csv"

usage() {
    sed -n '2,20p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
    exit 1
}

# runs_done SESSION BUNDLE: rows in sessions.csv with exit code 0 (column 4 session, 6 bundle, 11 exit)
runs_done() {
    [ -f "$SESSIONS" ] || { echo 0; return; }
    awk -F, -v s="$1" -v b="$2" 'NR > 1 && $4 == s && $6 == b && $11 == 0 { n++ } END { print n + 0 }' "$SESSIONS"
}

# on_machine WHAT TEST...: stop unless the test passes or FORCE=1
on_machine() {
    local what="$1"
    shift
    if ! "$@" && [ "${FORCE:-0}" != 1 ]; then
        echo "this stage runs $what; this is $(hostname). Run it there, or set FORCE=1." >&2
        exit 1
    fi
}
is_helena() { [ "$(hostname)" = helena ]; }
is_pi() { grep -qi raspberry /proc/device-tree/model 2> /dev/null; }

show_set() {    # show_set LABEL SUFFIX NAME...: one line per bundle with its state on this machine
    local label="$1" suffix="$2" name bundle
    shift 2
    echo "$label ($# bundles):"
    for name in "$@"; do
        bundle="$name$suffix"
        printf "    %-34s %-14s %-12s %s\n" "$bundle" \
            "$([ -f "weights/$name.tflite" ] && echo "tflite: yes" || echo "tflite: no")" \
            "$([ -f "data/pi/$bundle/bundle.json" ] && echo "packed" || echo "not packed")" \
            "main runs here: $(runs_done main "$bundle")"
    done
}

stage_list() {
    echo "state on $(hostname), in $ROOT  (MORE=${MORE:-0})"
    show_set "new, 60 members" "" "${NEW[@]}"
    show_set "full gallery, 91 members" "+crops" "${FULL[@]}"
    echo "thread sweep (${#THREADS[@]} bundles):"
    local name
    for name in "${THREADS[@]}"; do
        printf "    %-34s threads runs here: %s\n" "$name" "$(runs_done threads "$name")"
    done
    echo "mixed photos: $(find data/pi_mixed -maxdepth 2 -name mixed.json 2> /dev/null | wc -l) bundles in data/pi_mixed/"
}

stage_pack() {
    on_machine "on helena" is_helena
    local py="$ROOT/venv/bin/python" name packed=0 missing=0 failed=0 number=0
    [ -x "$py" ] || { echo "no Python at $py: run scripts/helena_upgrade.sh first" >&2; exit 1; }

    echo "[1/3] new 60-member bundles (${#NEW[@]}), through scripts/helena_pack.sh"
    scripts/helena_pack.sh "${NEW[@]}" || echo "      helena_pack.sh reported failures: see its summary above"

    echo "[2/3] full-gallery bundles (${#FULL[@]}), util/pi_pack.py --crops"
    for name in "${FULL[@]}"; do
        number=$((number + 1))
        echo
        echo "  == $number of ${#FULL[@]}: $name+crops"
        if [ ! -f "weights/$name.tflite" ]; then
            echo "     skipped: no weights/$name.tflite"
            missing=$((missing + 1))
        elif "$py" -u util/pi_pack.py "weights/$name.tflite" --crops; then      # pi_pack.py adds +crops to the name itself
            packed=$((packed + 1))
        else
            echo "     !! pi_pack.py failed for $name+crops; carrying on"
            failed=$((failed + 1))
        fi
    done

    echo
    echo "[3/3] summary: full gallery $packed packed, $missing skipped (no .tflite), $failed failed; new bundles: see the helena_pack.sh summary above"
    echo "      data/pi/: $(find data/pi -maxdepth 1 -mindepth 1 -type d | wc -l) bundles, $(du -sh data/pi | cut -f1)"
    echo "      next, on the laptop: scripts/fill_gaps.sh ship"
}

stage_ship() {
    echo "[1/2] bundles from helena -> this laptop (scripts/fetch_helena.sh)"
    scripts/fetch_helena.sh --progress || { echo "fetch failed: nothing sent to the Pis" >&2; exit 1; }
    echo "[2/2] code and bundles -> the Pis (scripts/sync.sh)"
    scripts/sync.sh --progress || { echo "sync reported a failure: see above" >&2; exit 1; }
    echo "summary: $(find data/pi -maxdepth 1 -mindepth 1 -type d | wc -l) bundles here in data/pi/, sent on"
    echo "next, on each Pi: scripts/fill_gaps.sh bench"
}

# pending SESSION NEED ROOT SUFFIX NAME...: fills TODO with the packed bundles that have fewer than NEED good runs
TODO=()
pending() {
    local session="$1" need="$2" root="$3" suffix="$4" name bundle done_runs
    shift 4
    TODO=()
    for name in "$@"; do
        bundle="$name$suffix"
        done_runs="$(runs_done "$session" "$bundle")"
        if [ ! -d "$root/$bundle" ]; then
            echo "      skip  $bundle: not in $root/ (pack and ship it first)"
        elif [ "$done_runs" -ge "$need" ]; then
            echo "      skip  $bundle: $done_runs runs already in $SESSIONS"
        else
            echo "      run   $bundle ($done_runs of $need runs so far)"
            TODO+=("$root/$bundle")
        fi
    done
}

stage_bench() {
    on_machine "on a Pi" is_pi
    local parts=() pass=() part ran=0 skipped=0 failed=0 mixed=() dir
    while [ "$#" -gt 0 ]; do
        case "$1" in
            main|full|threads|mixed) parts+=("$1"); shift ;;
            --meter) pass+=("$1"); shift ;;
            --cool|--gap|--repeats) pass+=("$1" "${2:?$1 needs a value}"); shift 2 ;;
            *) echo "unknown part or option: $1" >&2; usage ;;
        esac
    done
    [ "${#parts[@]}" -gt 0 ] || parts=(main full threads mixed)
    echo "parts: ${parts[*]}   options for pi_bench.sh: ${pass[*]:-none}   cpu $(awk '{printf "%.1f", $1 / 1000}' /sys/class/thermal/thermal_zone0/temp 2> /dev/null) C"
    echo "each part is one pi_bench.sh session: it asks for a note at its start"

    for part in "${parts[@]}"; do
        echo
        echo "== part: $part"
        case "$part" in
            main)    pending main 3 data/pi "" "${NEW[@]}" ;;
            full)    pending main 3 data/pi "+crops" "${FULL[@]}" ;;
            threads) pending threads 9 data/pi "" "${THREADS[@]}" ;;      # 3 thread counts x 3 runs
            mixed)
                mixed=()
                for dir in data/pi_mixed/*/; do
                    [ -f "$dir/mixed.json" ] && mixed+=("$(basename "$dir")")
                done
                pending mixed 1 data/pi_mixed "" ${mixed[@]+"${mixed[@]}"} ;;
        esac
        if [ "${#TODO[@]}" -eq 0 ]; then
            echo "      nothing to run for $part"
            skipped=$((skipped + 1))
            continue
        fi
        case "$part" in
            main|full) session=main ;;
            *)         session="$part" ;;
        esac
        echo "      scripts/pi_bench.sh $session ${pass[*]:-} (${#TODO[@]} bundles)"
        if scripts/pi_bench.sh "$session" ${pass[@]+"${pass[@]}"} "${TODO[@]}"; then
            ran=$((ran + 1))
        else
            echo "      !! part $part had failed runs; carrying on"
            failed=$((failed + 1))
        fi
    done

    echo
    echo "summary: ${#parts[@]} parts: $ran ran clean, $skipped had nothing left, $failed had failed runs"
    echo "next, on the laptop: scripts/fill_gaps.sh collect"
}

stage_collect() {
    echo "[1/2] results from the Pis -> this laptop (scripts/fetch_pi.sh)"
    scripts/fetch_pi.sh --progress || { echo "fetch failed" >&2; exit 1; }
    echo "[2/2] tables (util/pi_collect.py)"
    python3 util/pi_collect.py || { echo "pi_collect.py failed" >&2; exit 1; }
    echo "summary: tables rebuilt in results/pi/collected/"
    echo "note: mixed-photo results are in results/pi_mixed/ on the Pis; fetch_pi.sh may not bring them"
}

[ "$#" -ge 1 ] || usage
stage="$1"
shift
case "$stage" in
    list)    stage_list ;;
    pack)    stage_pack ;;
    ship)    stage_ship ;;
    bench)   stage_bench "$@" ;;
    collect) stage_collect ;;
    *)       usage ;;
esac
