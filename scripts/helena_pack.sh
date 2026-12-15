#!/usr/bin/env bash
# Pack bundles for the Pi: one util/pi_pack.py run per model, into data/pi/<model>/. Run this ON helena.
#
#   scripts/helena_pack.sh test             one small model (mobilenet_v3_small): does packing work?
#   scripts/helena_pack.sh keras            the EfficientNet-B0 and MobileNetV3-Small set (7 bundles)
#   scripts/helena_pack.sh vit              the BioCLIP and Pl@ntNet set (9 bundles; slow, the models run on the CPU)
#   scripts/helena_pack.sh all              keras, then vit (16 bundles)
#   scripts/helena_pack.sh list             show the sets and which .tflite files exist; packs nothing
#   scripts/helena_pack.sh NAME [NAME ...]  these models only, e.g. bioclip-dyn plantnet_vits-drop4-dyn
#
# Each bundle's gallery is embedded by its own .tflite (cached per model, so a second run is quick).
# A model that fails is reported and the rest carry on. A bundle that exists is refreshed, not duplicated.
# Everything printed is also written to results/pack/<set>__<time>.log (scripts/fetch_helena.sh brings the logs back).
# Then, on the laptop: scripts/fetch_helena.sh (brings data/pi/ back), scripts/sync.sh (sends it to the Pis).
set -uo pipefail

PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT"
PY="$PROJECT/venv/bin/python"       # the notebook kernel's environment

# The sets. Full int8 of the two transformers is left out: its embeddings are broken (16_vit_prune_quantize).
KERAS=(
    efficientnet_b0 efficientnet_b0-chan25ft efficientnet_b0-dyn efficientnet_b0-int8
    mobilenet_v3_small mobilenet_v3_small-minimal mobilenet_v3_small-dyn
)
VIT=(
    bioclip bioclip-dyn bioclip-drop2ft-dyn bioclip-drop4ft-dyn bioclip-drop6ft-dyn
    plantnet_vits plantnet_vits-dyn plantnet_vits-drop2-dyn plantnet_vits-drop6-dyn
)

usage() {
    sed -n '2,14p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
    exit 1
}

show() {
    local label="$1" name file
    shift
    echo "$label ($# models):"
    for name in "$@"; do
        file="weights/$name.tflite"
        if [ -f "$file" ]; then
            printf "    %-30s %8s   %s\n" "$name" "$(du -h "$file" | cut -f1)" \
                "$([ -f "data/pi/$name/bundle.json" ] && echo "bundle exists" || echo "not packed")"
        else
            printf "    %-30s %8s   %s\n" "$name" "-" "no $file"
        fi
    done
}

[ "$#" -ge 1 ] || usage
case "$1" in
    test)  MODELS=(mobilenet_v3_small) ;;
    keras) MODELS=("${KERAS[@]}") ;;
    vit)   MODELS=("${VIT[@]}") ;;
    all)   MODELS=("${KERAS[@]}" "${VIT[@]}") ;;
    list)  show "keras" "${KERAS[@]}"; show "vit" "${VIT[@]}"; exit 0 ;;
    -h|--help) usage ;;
    *)     MODELS=("$@") ;;
esac

if [ ! -x "$PY" ]; then
    echo "no Python at $PY: run scripts/helena_upgrade.sh first" >&2
    exit 1
fi

# From here on, everything printed (pi_pack.py's output too) also goes to the log
case "$1" in test|keras|vit|all) label="$1" ;; *) label="named" ;; esac
LOG="results/pack/${label}__$(date +%Y%m%d-%H%M%S).log"
mkdir -p results/pack
exec > >(tee "$LOG") 2>&1
echo "log: $LOG"

total="${#MODELS[@]}"
echo "[1/3] packing $total bundles into data/pi/ with $("$PY" --version 2>&1)"
show "      set" "${MODELS[@]}"

echo "[2/3] packing"
packed=()
missing=()
failed=()
number=0
started="$(date +%s)"
for name in "${MODELS[@]}"; do
    number=$((number + 1))
    file="weights/$name.tflite"
    echo
    echo "  == $number of $total: $name"
    if [ ! -f "$file" ]; then
        echo "     skipped: no $file"
        missing+=("$name")
        continue
    fi
    t0="$(date +%s)"
    if "$PY" -u util/pi_pack.py "$file"; then
        packed+=("$name")
        echo "     packed in $(( $(date +%s) - t0 )) s"
    else
        failed+=("$name")
        echo "     !! pi_pack.py failed for $name; carrying on"
    fi
done

echo
echo "[3/3] summary: ${#packed[@]} packed, ${#missing[@]} skipped (no .tflite), ${#failed[@]} failed, in $(( $(date +%s) - started )) s"
[ "${#packed[@]}" -gt 0 ]  && echo "      packed:  ${packed[*]}"
[ "${#missing[@]}" -gt 0 ] && echo "      skipped: ${missing[*]}"
[ "${#failed[@]}" -gt 0 ]  && echo "      failed:  ${failed[*]}"
[ -d data/pi ] && echo "      data/pi/: $(find data/pi -maxdepth 1 -mindepth 1 -type d | wc -l) bundles, $(du -sh data/pi | cut -f1)"
echo "      log: $LOG"
echo "      next, on the laptop: scripts/fetch_helena.sh, then scripts/sync.sh"
[ "${#failed[@]}" -eq 0 ]
