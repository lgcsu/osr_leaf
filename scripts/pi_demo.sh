#!/usr/bin/env bash
# One demo, start to finish: a few photos through a few models, boxes drawn, top five in the terminal.
#
#   scripts/pi_demo.sh run [bundle ...] [options]    ON the device: runs util/pi_demo.py, keeps a log, makes the sheets
#   scripts/pi_demo.sh sheets FOLDER                 anywhere with ImageMagick: one sheet per photo from a run's pictures
#
# run: defaults are 3 photos, seed 1, 3 s between photos, boxer auto. Anything after "run" goes to util/pi_demo.py
# and wins over the defaults (see util/pi_demo.py --help). No bundle named = the four picks below, in this order
# (numbers: full 91-member gallery, one photo, CM5; results/pi/meter/summary.csv):
#   bioclip-dyn            top Rank-5                       0.845 at 7.2 W
#   plantnet_vits-dyn      most Rank-5 per watt             0.812 at 5.6 W
#   mobilenet_v3_small     lowest power                     0.686 at 5.0 W
#   efficientnet_b0        the best CNN, no patch boxer     0.803 at 5.7 W
#   scripts/pi_demo.sh run data/pi_mixed/plantnet_vits-dyn data/pi_mixed/bioclip-dyn
#   scripts/pi_demo.sh run --sample 10 --pause 0            a wider draw, to choose photos from
#   scripts/pi_demo.sh run --top 3 --hand --seed 4
#
# Writes results/pi/demo_boxes/<time>/ :
#   <bundle>__<photo>__<boxer>.jpg    the photo with its boxes (from util/pi_demo.py)
#   sheet__<photo>.jpg                the same photo, one column per model (needs ImageMagick's montage)
#   demo.log                          everything the run printed
# results/pi/ is what scripts/fetch_pi.sh brings back to the laptop; there: scripts/pi_demo.sh sheets <folder>
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PY="${VENV_DIR:-$HOME/litert-venv}/bin/python"      # made by scripts/pi_gen5_litert.sh

# the demo's models when none is named: bundle name | why it is in the demo
PICKS=(
    "bioclip-dyn|top Rank-5"
    "plantnet_vits-dyn|most Rank-5 per watt"
    "mobilenet_v3_small|lowest power"
    "efficientnet_b0|the best CNN, no patch boxer"
)

usage() {
    sed -n '2,22p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
    exit 1
}

temp() {
    if [ -r /sys/class/thermal/thermal_zone0/temp ]; then
        awk '{printf "%.1f", $1 / 1000}' /sys/class/thermal/thermal_zone0/temp
    else
        echo "?"
    fi
}

# One sheet per photo: its pictures side by side, one column per model
make_sheets() {
    local folder="$1" made=0 stems stem files
    if ! command -v montage > /dev/null; then
        echo "sheets: montage not found here (ImageMagick). On the laptop, after scripts/fetch_pi.sh: scripts/pi_demo.sh sheets <folder>"
        return 0
    fi
    # file names are <bundle>__<photo>__<boxer>.jpg
    stems=$(find "$folder" -maxdepth 1 -name '*__*__*.jpg' ! -name 'sheet__*' -printf '%f\n' | awk -F'__' '{print $2}' | sort -u)
    if [ -z "$stems" ]; then
        echo "sheets: no pictures in $folder"
        return 1
    fi
    for stem in $stems; do
        mapfile -t files < <(find "$folder" -maxdepth 1 -name "*__${stem}__*.jpg" ! -name 'sheet__*' | sort)
        echo "sheets: $stem, ${#files[@]} picture(s) -> $folder/sheet__$stem.jpg"
        printf '          %s\n' "${files[@]##*/}"
        if montage "${files[@]}" -tile "${#files[@]}x1" -geometry '900x+8+8' -background white "$folder/sheet__$stem.jpg"; then
            made=$((made + 1))
        else
            echo "          montage failed for $stem"
        fi
    done
    echo "sheets: $made made in $folder"
}

mode="${1:-}"
[ -n "$mode" ] || usage
shift

case "$mode" in
sheets)
    [ $# -eq 1 ] && [ -d "$1" ] || usage
    make_sheets "${1%/}"
    ;;
run)
    if [ ! -x "$PY" ]; then
        echo "no python at $PY: run scripts/pi_gen5_litert.sh first, or set VENV_DIR"
        exit 1
    fi
    bundles=$(find data/pi_mixed -mindepth 2 -maxdepth 2 -name mixed.json 2> /dev/null | wc -l)
    if [ "$bundles" -eq 0 ]; then
        echo "no bundles in data/pi_mixed/: pack them with util/pi_pack_mixed.py and copy data/pi_mixed/ here"
        exit 1
    fi
    # no bundle folder among the arguments = the picks that are packed here
    picked=()
    named=0
    for arg in "$@"; do
        [ -f "$arg/mixed.json" ] && named=$((named + 1))
    done
    if [ "$named" -eq 0 ]; then
        echo "[0/3] no bundle named: the demo's picks"
        for pick in "${PICKS[@]}"; do
            name="${pick%%|*}"
            if [ -f "data/pi_mixed/$name/mixed.json" ]; then
                picked+=("data/pi_mixed/$name")
                echo "      $name: ${pick#*|}"
            else
                echo "      $name: ${pick#*|} -- not in data/pi_mixed/, skipped"
            fi
        done
        if [ "${#picked[@]}" -eq 0 ]; then
            echo "      none of the picks is packed here: every bundle in data/pi_mixed/ is used instead"
        fi
    else
        echo "[0/3] $named bundle(s) named on the command line"
    fi
    out="results/pi/demo_boxes/$(date '+%Y%m%d-%H%M%S')"
    mkdir -p "$out"
    echo "[1/3] demo on $(hostname): $bundles bundle(s) in data/pi_mixed/, cpu $(temp) C, $(date '+%H:%M:%S')"
    echo "      pictures and log -> $out/"
    echo "      extra arguments: ${*:-none}"

    echo "[2/3] util/pi_demo.py (3 photos, seed 1, 3 s between photos unless changed above)"
    "$PY" -u util/pi_demo.py --sample 3 --seed 1 --pause 3 --out "$out" "${picked[@]}" "$@" 2>&1 | tee "$out/demo.log"
    status=${PIPESTATUS[0]}
    pictures=$(find "$out" -maxdepth 1 -name '*__*__*.jpg' | wc -l)
    if [ "$status" -ne 0 ]; then
        echo "      util/pi_demo.py stopped with exit code $status ($pictures picture(s) saved before that); log: $out/demo.log"
        exit "$status"
    fi

    echo "[3/3] sheets"
    [ "$pictures" -gt 0 ] && make_sheets "$out"
    echo
    echo "done: $pictures picture(s), $(find "$out" -maxdepth 1 -name 'sheet__*.jpg' | wc -l) sheet(s), log $out/demo.log, cpu $(temp) C"
    echo "next, on the laptop: scripts/fetch_pi.sh, then look in results/pi/$(hostname)/demo_boxes/${out##*/}/"
    ;;
*)
    usage
    ;;
esac
