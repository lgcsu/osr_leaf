#!/usr/bin/env bash
# Push the osr_leaf notebooks, modules, requirements and scripts/helena_upgrade.sh to helena so the remote Jupyter
# kernel can run them. Re-run after every local edit.
#
#   scripts/sync_helena.sh              code only (small, seconds)
#   scripts/sync_helena.sh -n           dry run (extra args are passed straight to rsync)
#   IMAGES=1 scripts/sync_helena.sh     code + the labeled photo set
#   IMAGES=1 scripts/sync_helena.sh -n  dry run of both
#   CROPS=1 scripts/sync_helena.sh      code + the box crops only (IMAGES=1 pushes them too)
#
# Always pushed with the code, because they are small (about 3 MB):
#   img_processing/label-studio/exports/  ->  data/boxes/     the Label Studio box exports (JSON, JSON_MIN, COCO)
# Pushed with CROPS=1 or IMAGES=1, if the folder exists:
#   data/crops/<area>/                    ->  data/crops/     only if the crops were made here. Normally they are
#                                                         made on helena (util/make_crops.py there), so nothing to push
#
# The photo set is big, so it is opt-in. Measured 2026-12-11:
#   img_processing/full   1,346 JPEGs, 9.66 GB (9.0 GiB), mean 7.2 MB each
#     out_east 3.7G   out_north 3.2G   out_south 1.5G   out_west 420M   in_east 288M   in_west 50M
# rsync only sends files that are new or changed, so a re-run after the first push is quick.
# The photo push is a MIRROR: data/labeled/ on helena ends up with exactly the local JPEGs, so a photo
# renamed or removed locally is renamed or removed there too.
set -euo pipefail

# Logins and remote folders live in scripts/local.env (git-ignored; see local.env.example)
LOCAL_ENV="$(dirname "${BASH_SOURCE[0]}")/local.env"
if [ -f "$LOCAL_ENV" ]; then . "$LOCAL_ENV"; echo "settings: scripts/local.env"; fi
REMOTE="${REMOTE:-${HELENA_REMOTE:-helena}}"
DEST="${DEST:-${HELENA_DIR:-osr_leaf}}"       # the project folder on helena; a ~ expands there, not here
IMAGES="${IMAGES:-0}"
CROPS="${CROPS:-$IMAGES}"                       # IMAGES=1 pushes the crops too
BOXES_DIR=img_processing/label-studio/exports
CROPS_DIR=data/crops

cd "$(dirname "$0")/.."   # paths below are relative to the project root, wherever this is run from
shopt -s nullglob         # no notebooks yet -> drop the pattern instead of handing rsync a literal "*.ipynb"

echo "==> code -> ${REMOTE}:${DEST}/"
# --relative keeps the directory level on helena: ./notebooks/x.ipynb -> DEST/notebooks/x.ipynb
# --mkpath creates DEST if it doesn't exist yet
# --update skips files that are newer on helena: notebooks edited in the remote Jupyter don't get clobbered
# venv/, weights/ and data/cache/ live on helena and are not synced back
rsync -av --mkpath --update --relative "$@" \
    ./requirements.txt \
    ./requirements-torch.txt \
    ./requirements-convert.txt \
    ./notebooks/*.ipynb \
    ./notebooks/*.py \
    ./scripts/helena_upgrade.sh \
    ./scripts/helena_convert.sh \
    ./util/convert_variants.py \
    ./util/qat_plantnet.py \
    ./util/make_crops.py \
    ./scripts/helena_ginjinn.sh \
    ./util/pi_pack.py \
    ./util/patch_boxes.py \
    ./util/pi_pack_mixed.py \
    ./util/pi_identify_mixed.py \
    ./util/pi_identify.py \
    ./util/ginjinn_convert.py \
    ./util/pi_ginjinn.py \
    ./scripts/helena_pack.sh \
    ./scripts/fill_gaps.sh \
    ./scripts/qat_run.sh \
    ./util/fetch_inat_negatives.py \
    ./util/inat_species.csv \
    "${REMOTE}:${DEST}/"

if [ -d "$BOXES_DIR" ]; then
    echo "==> box exports -> ${REMOTE}:${DEST}/data/boxes/  ($(find "$BOXES_DIR" -type f | wc -l) files, $(du -sh "$BOXES_DIR" | cut -f1))"
    # Not a mirror: an export removed here stays on helena. They are dated, so nothing is overwritten by mistake.
    rsync -av --mkpath "$@" "./$BOXES_DIR/" "${REMOTE}:${DEST}/data/boxes/"
else
    echo "==> box exports skipped: no $BOXES_DIR here"
fi

if [ "$IMAGES" = 1 ]; then
    echo "==> labeled photos -> ${REMOTE}:${DEST}/data/labeled/  (about 9.7 GB on the first push)"
    # Area folders arrive as data/labeled/<area>/, which is what notebooks/leaf_data.py reads. No other step.
    # Only the JPEGs go: the three filter rules mean "enter every folder, take *.jpg, drop the rest".
    # --delete-after  a JPEG on helena that no longer exists here (renamed or removed) is deleted, once the
    #                 transfer is done. Only *.jpg under data/labeled/ can be deleted: files the filter
    #                 excludes are protected, and nothing outside data/labeled/ is touched.
    # --fuzzy         a renamed photo is rebuilt on helena from its old copy in the same folder instead of
    #                 being uploaded again (which is why the delete has to wait until after).
    rsync -av --progress --mkpath --delete-after --fuzzy "$@" \
        --include '*/' --include '*.jpg' --exclude '*' \
        ./img_processing/full/ \
        "${REMOTE}:${DEST}/data/labeled/"
else
    echo "==> photos skipped (IMAGES=1 to push them)"
fi

if [ "$CROPS" = 1 ] && [ -d "$CROPS_DIR" ]; then
    echo "==> box crops -> ${REMOTE}:${DEST}/data/crops/  ($(find "$CROPS_DIR" -type f -name '*.jpg' | wc -l) JPEGs, $(du -sh "$CROPS_DIR" | cut -f1))"
    # A MIRROR like the photos: a crop removed or renamed here (box redrawn or deleted) goes on helena too.
    # Only *.jpg under data/crops/ can be deleted there.
    rsync -av --progress --mkpath --delete-after "$@" \
        --include '*/' --include '*.jpg' --exclude '*' \
        "./$CROPS_DIR/" \
        "${REMOTE}:${DEST}/data/crops/"
elif [ "$CROPS" = 1 ]; then
    echo "==> box crops skipped: no $CROPS_DIR here yet (util/make_crops.py writes it)"
else
    echo "==> box crops skipped (CROPS=1 to push them)"
fi

echo "==> done: code synced$([ "$IMAGES" = 1 ] && echo ', photos mirrored (re-run 01_preprocessing to rebuild the catalogue)')$([ "$CROPS" = 1 ] && [ -d "$CROPS_DIR" ] && echo ', crops mirrored')"
