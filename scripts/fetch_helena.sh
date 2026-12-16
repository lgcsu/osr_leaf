#!/usr/bin/env bash
# Pull results from helena back to this laptop. The opposite direction of scripts/sync_helena.sh.
#
#   scripts/fetch_helena.sh               caches + converted models (small)
#   scripts/fetch_helena.sh -n            dry run (extra args go straight to rsync)
#   CROPS=1 scripts/fetch_helena.sh       also the box crops
#   NOTEBOOKS=1 scripts/fetch_helena.sh   also notebooks that are newer on helena
#   NEGATIVES=1 scripts/fetch_helena.sh   also the iNaturalist photos (their credits table always comes)
#
# What comes back, and where it lands here:
#   data/cache/        catalogues, detector boxes, embeddings      -> data/cache/
#   weights/*.tflite   converted models, ready for the Pi          -> weights/
#   weights/*.pth      small trained weights (the plant detector)  -> weights/
#   data/pi/           bundles for the Pi, if any are packed       -> data/pi/   (scripts/sync.sh sends them on)
#   data/pi_mixed/     mixed-photo bundles (util/pi_pack_mixed.py) -> data/pi_mixed/   (the same)
#   results/pack/      logs of scripts/helena_pack.sh runs            -> results/pack/
#   data/crops/        box crops (CROPS=1)                         -> data/crops/
#   data/negatives/    iNaturalist credits: attribution.csv, ATTRIBUTION.md (always)
#                      and the photos themselves (NEGATIVES=1)     -> data/negatives/
#
# Never deletes anything here, and never overwrites a local file that is newer.
# Not fetched: photos, resized variants, downloaded model weights (big, and rebuildable on helena).
set -euo pipefail

# Logins and remote folders live in scripts/local.env (git-ignored; see local.env.example)
LOCAL_ENV="$(dirname "${BASH_SOURCE[0]}")/local.env"
if [ -f "$LOCAL_ENV" ]; then . "$LOCAL_ENV"; echo "settings: scripts/local.env"; fi
REMOTE="${REMOTE:-${HELENA_REMOTE:-helena}}"
SRC="${SRC:-${HELENA_DIR:-osr_leaf}}"         # the project folder on helena; a ~ expands there, not here
CROPS="${CROPS:-0}"
NOTEBOOKS="${NOTEBOOKS:-0}"
NEGATIVES="${NEGATIVES:-0}"

cd "$(dirname "$0")/.."   # project root

echo "==> caches <- ${REMOTE}:${SRC}/data/cache/"
rsync -av --update --mkpath "$@" "${REMOTE}:${SRC}/data/cache/" ./data/cache/

echo "==> models <- ${REMOTE}:${SRC}/weights/  (*.tflite and *.pth at the top level only)"
rsync -av --update --mkpath "$@" \
    --include '*.tflite' --include '*.pth' --exclude '*' \
    "${REMOTE}:${SRC}/weights/" ./weights/

# Bundles made by util/pi_pack.py. ssh test first: rsync fails on a missing folder.
if ssh "$REMOTE" "test -d ${SRC}/data/pi"; then
    echo "==> Pi bundles <- ${REMOTE}:${SRC}/data/pi/"
    rsync -av --update --mkpath --progress "$@" "${REMOTE}:${SRC}/data/pi/" ./data/pi/
else
    echo "==> Pi bundles: no data/pi/ on helena yet (run util/pi_pack.py there)"
fi

if ssh "$REMOTE" "test -d ${SRC}/data/pi_mixed"; then
    echo "==> mixed-photo bundles <- ${REMOTE}:${SRC}/data/pi_mixed/"
    rsync -av --update --mkpath --progress "$@" "${REMOTE}:${SRC}/data/pi_mixed/" ./data/pi_mixed/
else
    echo "==> mixed-photo bundles: no data/pi_mixed/ on helena yet (run util/pi_pack_mixed.py there)"
fi

if ssh "$REMOTE" "test -d ${SRC}/results/pack"; then
    echo "==> packing logs <- ${REMOTE}:${SRC}/results/pack/"
    rsync -av --update --mkpath "$@" "${REMOTE}:${SRC}/results/pack/" ./results/pack/
fi

if [ "$CROPS" = 1 ]; then
    echo "==> box crops <- ${REMOTE}:${SRC}/data/crops/"
    rsync -av --update --mkpath --progress "$@" \
        --include '*/' --include '*.jpg' --exclude '*' \
        "${REMOTE}:${SRC}/data/crops/" ./data/crops/
    echo "    note: data/crops/ now exists here, so IMAGES=1 or CROPS=1 scripts/sync_helena.sh will mirror it back"
else
    echo "==> box crops skipped (CROPS=1 to fetch them)"
fi

# The credits always travel with the results; the photos only on request. ssh test first: rsync fails on a missing folder.
if ssh "$REMOTE" "test -d ${SRC}/data/negatives"; then
    if [ "$NEGATIVES" = 1 ]; then
        echo "==> iNaturalist photos + credits <- ${REMOTE}:${SRC}/data/negatives/"
        rsync -av --update --mkpath --progress "$@" \
            --include '*/' --include '*.jpg' --include '*.jpeg' --include '*.png' \
            --include 'attribution.csv' --include 'ATTRIBUTION.md' --exclude '*' \
            "${REMOTE}:${SRC}/data/negatives/" ./data/negatives/
    else
        echo "==> iNaturalist credits <- ${REMOTE}:${SRC}/data/negatives/  (NEGATIVES=1 to fetch the photos too)"
        rsync -av --update --mkpath --prune-empty-dirs "$@" \
            --include '*/' --include 'attribution.csv' --include 'ATTRIBUTION.md' --exclude '*' \
            "${REMOTE}:${SRC}/data/negatives/" ./data/negatives/
    fi
else
    echo "==> iNaturalist photos: no data/negatives/ on helena yet (run util/fetch_inat_negatives.py there)"
fi

if [ "$NOTEBOOKS" = 1 ]; then
    echo "==> notebooks <- ${REMOTE}:${SRC}/notebooks/  (only those newer on helena)"
    rsync -av --update "$@" --include '*.ipynb' --exclude '*' "${REMOTE}:${SRC}/notebooks/" ./notebooks/
else
    echo "==> notebooks skipped (NOTEBOOKS=1 to fetch them)"
fi

echo "==> done. Here now:"
for d in data/cache weights data/pi data/pi_mixed data/crops data/negatives; do
    [ -d "$d" ] && echo "    $d: $(find "$d" -type f | wc -l) files, $(du -sh "$d" | cut -f1)"
done
