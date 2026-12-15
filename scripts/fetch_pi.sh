#!/usr/bin/env bash
# Pull benchmark results from the edge devices back to this laptop. The opposite direction of scripts/sync.sh.
#
#   scripts/fetch_pi.sh              from every host
#   scripts/fetch_pi.sh -n           dry run (extra args go straight to rsync)
#   HOSTS="nellie" scripts/fetch_pi.sh            from just one host
#
# Each device's results/pi/ lands in its own folder here, results/pi/<host>/, so two devices never
# overwrite each other's sessions.csv. Nothing is deleted, here or there.
# Then: util/pi_collect.py turns them into the report's tables and plot.
set -uo pipefail

# pi5 = nellie, cm5 = lucia (same as scripts/sync.sh)
# Logins and remote folders live in scripts/local.env (git-ignored; see local.env.example)
LOCAL_ENV="$(dirname "${BASH_SOURCE[0]}")/local.env"
if [ -f "$LOCAL_ENV" ]; then . "$LOCAL_ENV"; echo "settings: scripts/local.env"; fi
DEFAULT_HOSTS="${PI_HOSTS:-nellie lucia}"
read -r -a HOSTS <<< "${HOSTS:-$DEFAULT_HOSTS}"
REMOTE_DIR="${REMOTE_DIR:-osr_leaf}"

cd "$(dirname "${BASH_SOURCE[0]}")/.."

fetched=()
empty=()
failed=()
for host in "${HOSTS[@]}"; do
    name="${host#*@}"
    dest="results/pi/$name"
    echo "==> $host:$REMOTE_DIR/results/pi/ -> $dest/"
    if ! ssh "$host" "test -d $REMOTE_DIR/results/pi"; then
        echo "    nothing there yet (or the host is not reachable)"
        empty+=("$name")
        continue
    fi
    if rsync -av --mkpath --progress "$@" "$host:$REMOTE_DIR/results/pi/" "$dest/"; then
        fetched+=("$name")
        runs="$(find "$dest" -name summary.json 2> /dev/null | wc -l)"
        logs="$(find "$dest/logs" -name '*.log' 2> /dev/null | wc -l)"
        echo "    $dest: $runs runs with a summary, $logs logs, $(du -sh "$dest" | cut -f1)"
    else
        failed+=("$name")
    fi
done

echo
echo "summary: fetched ${#fetched[@]} (${fetched[*]:-none}), nothing to fetch ${#empty[@]} (${empty[*]:-none}), failed ${#failed[@]} (${failed[*]:-none})"
echo "next: util/pi_collect.py"
[ "${#failed[@]}" -eq 0 ]
