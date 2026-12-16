#!/usr/bin/env bash
# The laptop half of the operating-point demo: bring the newest run back, make the sheets, open them.
# The device half, run there first: scripts/pi_demo_op.sh run
#
#   scripts/demo.sh                 from lucia (the CM5)
#   scripts/demo.sh nellie          from the Pi 5
#   scripts/demo.sh --no-fetch      the newest run already on this laptop
#
# Steps: scripts/fetch_pi.sh -> scripts/pi_demo_op.sh sheets (the sheets and the results table) -> open
set -uo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

# Logins and remote folders live in scripts/local.env (git-ignored; see local.env.example)
LOCAL_ENV="scripts/local.env"
if [ -f "$LOCAL_ENV" ]; then . "$LOCAL_ENV"; echo "settings: $LOCAL_ENV"; fi

name="lucia"
fetch=1
for arg in "$@"; do
    case "$arg" in
    --no-fetch) fetch=0 ;;
    nellie | lucia) name="$arg" ;;
    *) sed -n '2,9p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 1 ;;
    esac
done

# the ssh target for that name, from PI_HOSTS when it is listed there
target="$name"
for host in ${PI_HOSTS:-}; do
    [ "${host#*@}" = "$name" ] && target="$host"
done

fetch_status=0
if [ "$fetch" -eq 1 ]; then
    echo "[1/3] fetch: scripts/fetch_pi.sh from $name"
    HOSTS="$target" scripts/fetch_pi.sh || fetch_status=$?
    [ "$fetch_status" -eq 0 ] || echo "      fetch ended with exit code $fetch_status: going on with what is here"
else
    echo "[1/3] fetch skipped (--no-fetch)"
fi

echo
folder=$(find "results/pi/$name/demo_op" -mindepth 1 -maxdepth 1 -type d 2> /dev/null | sort | tail -1)
if [ -z "$folder" ]; then
    echo "[2/3] no demo run under results/pi/$name/demo_op/: run scripts/pi_demo_op.sh run on $name first"
    exit 1
fi
echo "[2/3] sheets and results from the newest run: $folder"
sheets_status=0
scripts/pi_demo_op.sh sheets "$folder" || sheets_status=$?

echo
mapfile -t sheets < <(find "$folder" -maxdepth 1 -name 'sheet__*.jpg' | sort)
echo "[3/3] open ${#sheets[@]} sheet(s)"
for sheet in "${sheets[@]}"; do
    echo "      $sheet"
    if command -v xdg-open > /dev/null; then xdg-open "$sheet" > /dev/null 2>&1 & fi
done
command -v xdg-open > /dev/null || echo "      xdg-open not found: open them by hand"

echo
echo "summary: $name, run $folder: fetch exit $fetch_status, sheets exit $sheets_status, ${#sheets[@]} sheet(s) opened"
[ "$fetch_status" -eq 0 ] && [ "$sheets_status" -eq 0 ] && [ "${#sheets[@]}" -gt 0 ]
