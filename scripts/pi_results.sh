#!/usr/bin/env bash
# Pull every result from the edge devices to this laptop, then rebuild the tables. Run this on the laptop.
# Wraps the three steps that were run by hand:
#   1. scripts/fetch_pi.sh        timed runs:      <pi>:results/pi/        -> results/pi/<host>/
#   2. rsync                      mixed photos:    <pi>:results/pi_mixed/  -> results/pi_mixed/<host>/
#   3. util/pi_collect.py         tables and plots from what is here now
#
#   scripts/pi_results.sh                  every host
#   scripts/pi_results.sh nellie           just one (short names; the login comes from scripts/local.env)
#   scripts/pi_results.sh -n nellie        dry run: show what would be fetched, collect nothing
#   scripts/pi_results.sh --no-collect     fetch only
#
# Nothing is deleted, here or on the devices. Step 3 rewrites results/pi/collected/ and docs/tex/plots/.
set -uo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

# Logins and remote folders live in scripts/local.env (git-ignored; see local.env.example)
if [ -f scripts/local.env ]; then . scripts/local.env; echo "settings: scripts/local.env"; fi
read -r -a KNOWN <<< "${HOSTS:-${PI_HOSTS:-nellie lucia}}"
REMOTE_DIR="${REMOTE_DIR:-osr_leaf}"

dry=0
collect=1
wanted=()
for arg in "$@"; do
    case "$arg" in
        -n|--dry-run) dry=1 ;;
        --no-collect) collect=0 ;;
        -h|--help)    sed -n '2,13p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
        -*)           echo "unknown option: $arg" >&2; exit 1 ;;
        *)            wanted+=("$arg") ;;
    esac
done

# Short names -> the entries of the host list (which may carry a login)
targets=()
if [ "${#wanted[@]}" -eq 0 ]; then
    targets=("${KNOWN[@]}")
else
    for name in "${wanted[@]}"; do
        found=""
        for host in "${KNOWN[@]}"; do
            [ "${host#*@}" = "$name" ] && found="$host"
        done
        if [ -z "$found" ]; then
            known_names=()
            for host in "${KNOWN[@]}"; do known_names+=("${host#*@}"); done
            echo "unknown host: $name (known: ${known_names[*]})" >&2
            exit 1
        fi
        targets+=("$found")
    done
fi
names=()
for host in "${targets[@]}"; do names+=("${host#*@}"); done

rsync_flags=(-av --mkpath --progress)
[ "$dry" = 1 ] && rsync_flags+=(-n)
echo "hosts: ${names[*]}   dry run: $([ "$dry" = 1 ] && echo yes || echo no)   collect: $([ "$collect" = 1 ] && [ "$dry" = 0 ] && echo yes || echo no)"

echo
echo "[1/3] timed runs: results/pi/ (scripts/fetch_pi.sh)"
timed="ok"
pass=(--progress)
[ "$dry" = 1 ] && pass+=(-n)
HOSTS="${targets[*]}" scripts/fetch_pi.sh "${pass[@]}" || timed="FAILED"

echo
echo "[2/3] mixed photos (detectors, GinJinn2): results/pi_mixed/"
mixed_ok=()
mixed_none=()
mixed_failed=()
for host in "${targets[@]}"; do
    name="${host#*@}"
    dest="results/pi_mixed/$name"
    echo "==> $name:$REMOTE_DIR/results/pi_mixed/ -> $dest/"
    if ! ssh "$host" "test -d $REMOTE_DIR/results/pi_mixed"; then
        echo "    nothing there yet (or the host is not reachable)"
        mixed_none+=("$name")
    elif rsync "${rsync_flags[@]}" "$host:$REMOTE_DIR/results/pi_mixed/" "$dest/"; then
        mixed_ok+=("$name")
        echo "    $dest: $(find "$dest" -name summary.json 2> /dev/null | wc -l) runs with a summary, $(du -sh "$dest" 2> /dev/null | cut -f1)"
    else
        mixed_failed+=("$name")
    fi
done

echo
collected="skipped"
if [ "$dry" = 1 ]; then
    echo "[3/3] tables: skipped (dry run)"
elif [ "$collect" = 0 ]; then
    echo "[3/3] tables: skipped (--no-collect)"
elif [ "$timed" != ok ]; then
    echo "[3/3] tables: skipped (the fetch in step 1 failed)"
else
    echo "[3/3] tables and plots (util/pi_collect.py)"
    if python3 util/pi_collect.py; then collected="ok"; else collected="FAILED"; fi
fi

echo
echo "summary: hosts ${names[*]}"
echo "    timed runs    $timed"
echo "    mixed photos  fetched ${#mixed_ok[@]} (${mixed_ok[*]:-none}), nothing there ${#mixed_none[@]} (${mixed_none[*]:-none}), failed ${#mixed_failed[@]} (${mixed_failed[*]:-none})"
echo "    tables        $collected"
[ "$collected" = ok ] && echo "    check: git diff --stat docs/tex/plots results/pi/collected"
[ "$timed" = ok ] && [ "${#mixed_failed[@]}" -eq 0 ] && [ "$collected" != FAILED ]
