#!/usr/bin/env bash
# Push the code in the project dir (the parent of scripts/) to the edge devices
# with rsync (code only, see CODE_EXTS), then the packed bundles in data/pi/
# (model, gallery, test photos; made by util/pi_pack.py). Run this on the laptop.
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

# Bundles: every folder in data/pi/ that has a bundle.json
BUNDLES=()
for dir in "${SRC}data/pi"/*/; do
    [ -f "${dir}bundle.json" ] && BUNDLES+=("$(basename "$dir")")
done

failed=()
for host in "${HOSTS[@]}"; do
    echo "==> code -> $host:$REMOTE_DIR"
    if ! rsync -avz --prune-empty-dirs \
            "${FILTERS[@]}" \
            "$@" \
            "$SRC" "$host:$REMOTE_DIR/"; then
        failed+=("$host (code)")
        continue
    fi
    if [ "${#BUNDLES[@]}" -eq 0 ]; then
        echo "==> bundles: none in data/pi/ here (pack on helena, then scripts/fetch_helena.sh)"
        continue
    fi
    echo "==> ${#BUNDLES[@]} bundles ($(du -sh "${SRC}data/pi" | cut -f1)) -> $host:$REMOTE_DIR/data/pi/: ${BUNDLES[*]}"
    # no -z: models and JPEGs do not compress, and the Pi's CPU is the slow end
    if ! rsync -av --mkpath --progress "$@" "${SRC}data/pi/" "$host:$REMOTE_DIR/data/pi/"; then
        failed+=("$host (bundles)")
    fi
done

if [ "${#failed[@]}" -gt 0 ]; then
    echo "sync FAILED for: ${failed[*]}" >&2
    exit 1
fi
echo "synced to: ${HOSTS[*]} (code, ${#BUNDLES[@]} bundles)"
