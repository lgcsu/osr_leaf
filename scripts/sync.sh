#!/usr/bin/env bash
# Push the code in the project dir (the parent of scripts/) to the edge devices
# with rsync (code only, see CODE_EXTS), then the packed bundles in data/pi/
# (model, gallery, test photos; made by util/pi_pack.py) and data/pi_mixed/
# (mixed photos, boxes, patch models; made by util/pi_pack_mixed.py). Run this on the laptop.
# Nothing is deleted on the devices.
#
#   scripts/sync.sh              sync to every host
#   scripts/sync.sh -n           dry run (extra args are passed straight to rsync)
#   HOSTS="nellie" scripts/sync.sh            sync to just one host
set -uo pipefail

# pi5 = nellie, cm5 = lucia
# Logins and remote folders live in scripts/local.env (git-ignored; see local.env.example)
LOCAL_ENV="$(dirname "${BASH_SOURCE[0]}")/local.env"
if [ -f "$LOCAL_ENV" ]; then . "$LOCAL_ENV"; echo "settings: scripts/local.env"; fi
DEFAULT_HOSTS="${PI_HOSTS:-nellie lucia}"
read -r -a HOSTS <<< "${HOSTS:-$DEFAULT_HOSTS}"

REMOTE_DIR="${REMOTE_DIR:-osr_leaf}"   # relative to the remote home dir

# Project root is one level up from scripts/.
# trailing slash = copy the contents of that dir, not the dir itself
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/"

# Only code gets synced: add an extension here to let more file types through.
CODE_EXTS=(sh py)

# rsync takes the first matching rule, so order matters:
#   1. skip junk dirs (venvs are full of .py files we don't want)
#   2. descend into every other dir
#   3. let code files through
#   4. drop everything else
FILTERS=(
    --exclude '.git/'
    --exclude '__pycache__/'
    --exclude '.venv/'
    --exclude 'litert-venv/'
    --exclude '/img_processing/'     # photo workspace stays on the laptop
    --include '*/'
)
for ext in "${CODE_EXTS[@]}"; do
    FILTERS+=(--include "*.$ext")
done
FILTERS+=(--exclude '*')

# Bundle folders, and the file that marks a packed bundle in each
BUNDLE_ROOTS=(data/pi data/pi_mixed)
BUNDLE_FILES=(bundle.json mixed.json)

# names of the packed bundles in one of them
bundles_in() {
    local dir
    for dir in "${SRC}$1"/*/; do
        [ -f "${dir}$2" ] && basename "$dir"
    done
}

failed=()
sent=()
for host in "${HOSTS[@]}"; do
    echo "==> code -> $host:$REMOTE_DIR"
    if ! rsync -avz --prune-empty-dirs \
            "${FILTERS[@]}" \
            "$@" \
            "$SRC" "$host:$REMOTE_DIR/"; then
        failed+=("$host (code)")
        continue
    fi
    for i in "${!BUNDLE_ROOTS[@]}"; do
        root="${BUNDLE_ROOTS[$i]}"
        mapfile -t names < <(bundles_in "$root" "${BUNDLE_FILES[$i]}")
        if [ "${#names[@]}" -eq 0 ]; then
            echo "==> bundles: none in $root/ here (pack on helena, then scripts/fetch_helena.sh)"
            continue
        fi
        echo "==> ${#names[@]} bundles ($(du -sh "${SRC}$root" | cut -f1)) -> $host:$REMOTE_DIR/$root/: ${names[*]}"
        # no -z: models and JPEGs do not compress, and the Pi's CPU is the slow end
        if rsync -av --mkpath --progress "$@" "${SRC}$root/" "$host:$REMOTE_DIR/$root/"; then
            sent+=("$host: ${#names[@]} in $root")
        else
            failed+=("$host ($root)")
        fi
    done
done

if [ "${#failed[@]}" -gt 0 ]; then
    echo "sync FAILED for: ${failed[*]}" >&2
    exit 1
fi
echo "synced to: ${HOSTS[*]} (code)"
for line in "${sent[@]}"; do
    echo "    bundles, $line"
done
