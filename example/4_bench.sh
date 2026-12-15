#!/usr/bin/env bash
# Step 4: benchmark sessions. Run ON the device, from this folder.
#
#   ./4_bench.sh smoke   [bundle ...]    does everything load and run?   10 photos, once
#   ./4_bench.sh main    [bundle ...]    the report numbers              all photos, 3 runs in a row per model
#   ./4_bench.sh threads [bundle ...]    1 / 2 / 4 threads               50 photos, 3 runs per setting
#   ./4_bench.sh demo    BUNDLE [n]      n random photos, step by step, each saved as a picture
#
# Options, after the session name:
#   --gap SECONDS     idle time before and after each run (default 10; smoke 2). A flat stretch on the power meter.
#   --repeats N       runs in a row per setting
#   --cool DEGREES    before each run, wait until the CPU is at or below this (gives up after 10 minutes)
#   --meter           after each run, ask for the USB meter's idle and run watts
#
# No bundle named = every bundle in out/bundles/. PYTHON picks the interpreter (default python3).
#
# Each run gets a folder out/results/<session>__<bundle>__t<threads>__r<repeat>__<time>/ :
#   run.log, predictions.csv, summary.json (from 3_identify.py)
#   stats.csv    every 2 s: CPU temperature and frequency, throttled flags, board power from the Pi's power chip
# and one row in out/results/sessions.csv.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

PY="${PYTHON:-python3}"
OUT="${LEAF_OUT:-out}"
RESULTS="$OUT/results"
SESSIONS="$RESULTS/sessions.csv"

usage() { sed -n '2,20p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 1; }
now() { date '+%Y-%m-%d %H:%M:%S'; }
temp() { awk '{printf "%.1f", $1 / 1000}' /sys/class/thermal/thermal_zone0/temp 2> /dev/null || echo "?"; }

# Board power in W from the Pi 5 power chip: sum of volts x amps over its rails. Empty off a Pi.
# Reads below a USB meter (it sits after the regulator): a second trace, not the reported figure.
chip_watts() {
    command -v vcgencmd > /dev/null || return 0
    vcgencmd pmic_read_adc 2> /dev/null | awk '
        { split($2, kv, "="); rail = $1 }
        rail ~ /_A$/ { sub(/_A$/, "", rail); amps[rail] = kv[2] + 0 }
        rail ~ /_V$/ { sub(/_V$/, "", rail); volts[rail] = kv[2] + 0 }
        END { for (rail in amps) if (rail in volts) watts += amps[rail] * volts[rail]; if (watts > 0) printf "%.3f", watts }'
}

sample_stats() {    # sample_stats FILE: one line every 2 s until killed
    echo "time,cpu_temp_c,cpu_khz,throttled,chip_w" > "$1"
    while true; do
        echo "$(now),$(temp),$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq 2> /dev/null),$(vcgencmd get_throttled 2> /dev/null | cut -d= -f2),$(chip_watts)" >> "$1"
        sleep 2
    done
}

cool_to() {         # cool_to DEGREES: wait for the CPU to cool; after 10 minutes, carry on
    local waited=0
    while awk -v t="$(temp)" -v limit="$1" 'BEGIN { exit !(t + 0 > limit + 0) }'; do
        [ "$waited" -ge 600 ] && { echo "     still $(temp) C after ${waited}s: running anyway"; return 0; }
        echo "     $(now)  cooling: cpu $(temp) C, waiting for $1 C (${waited}s so far)"
        sleep 5
        waited=$((waited + 5))
    done
}

SAMPLER=""
stop_sampler() { [ -n "$SAMPLER" ] && kill "$SAMPLER" 2> /dev/null && wait "$SAMPLER" 2> /dev/null; SAMPLER=""; }
trap stop_sampler EXIT

[ "$#" -ge 1 ] || usage
session="$1"; shift
"$PY" -c "import numpy, PIL; from ai_edge_litert.interpreter import Interpreter" 2> /dev/null \
    || { echo "$PY is missing a package: pip install numpy pillow ai-edge-litert" >&2; exit 1; }

if [ "$session" = demo ]; then
    [ "$#" -ge 1 ] || usage
    exec "$PY" -u 3_identify.py "$1" --demo --sample "${2:-3}" --pause 3
fi

#            photos  threads  repeats  gap
case "$session" in
    smoke)   limit=10; thread_list="4";     repeats=1; gap=2 ;;
    main)    limit=""; thread_list="4";     repeats=3; gap=10 ;;
    threads) limit=50; thread_list="1 2 4"; repeats=3; gap=10 ;;
    *)       usage ;;
esac
cool=""; meter=0; bundles=()
while [ "$#" -gt 0 ]; do
    case "$1" in
        --gap)     gap="${2:?--gap needs seconds}"; shift 2 ;;
        --repeats) repeats="${2:?--repeats needs a number}"; shift 2 ;;
        --cool)    cool="${2:?--cool needs a temperature}"; shift 2 ;;
        --meter)   meter=1; shift ;;
        -*)        echo "unknown option $1" >&2; usage ;;
        *)         bundles+=("${1%/}"); shift ;;
    esac
done
if [ "${#bundles[@]}" -eq 0 ]; then
    for dir in "$OUT"/bundles/*/; do [ -f "$dir/bundle.json" ] && bundles+=("${dir%/}"); done
fi
[ "${#bundles[@]}" -gt 0 ] || { echo "no bundle in $OUT/bundles/: run 2_pack.py, or rsync the bundles here" >&2; exit 1; }

device="$(tr -d '\0' < /proc/device-tree/model 2> /dev/null || uname -m)"
total=$(( ${#bundles[@]} * $(wc -w <<< "$thread_list") * repeats ))
mkdir -p "$RESULTS"
[ -f "$SESSIONS" ] || echo "start,end,seconds,session,device,bundle,threads,repeat,photos,exit,temp_start_c,temp_end_c,idle_w,run_w,folder" > "$SESSIONS"
echo "[1/3] session '$session' on $device, $(now), cpu $(temp) C"
echo "      ${#bundles[@]} bundles x threads ($thread_list) x $repeats runs = $total runs; photos: ${limit:-all}; idle ${gap}s around each run; cool to: ${cool:-not asked}"
echo "      throttled flags now: $(vcgencmd get_throttled 2> /dev/null || echo 'no vcgencmd here')   chip power now: $(chip_watts) W"

echo "[2/3] running"
number=0; ok=0; failed=()
for bundle in "${bundles[@]}"; do
    name="$(basename "$bundle")"
    for threads in $thread_list; do
        for repeat in $(seq 1 "$repeats"); do
            number=$((number + 1))
            folder="$RESULTS/${session}__${name}__t${threads}__r${repeat}__$(date +%Y%m%d-%H%M%S)"
            mkdir -p "$folder"
            cmd=("$PY" -u 3_identify.py "$bundle" --threads "$threads" -q --run-dir "$folder")
            [ -n "$limit" ] && cmd+=(--limit "$limit")
            [ -n "$cool" ] && cool_to "$cool"

            echo
            echo "######## RUN $number of $total   $name   $threads threads   run $repeat of $repeats   $(now) ########"
            sample_stats "$folder/stats.csv" &
            SAMPLER=$!
            sleep "$gap"
            temp_start="$(temp)"; start="$(now)"; t0="$(date +%s)"
            echo "     >>> START $start  cpu $temp_start C"
            "${cmd[@]}" 2>&1 | tee "$folder/run.log"
            code="${PIPESTATUS[0]}"
            end="$(now)"; seconds=$(( $(date +%s) - t0 )); temp_end="$(temp)"
            echo "     <<< END   $end  ${seconds}s  cpu $temp_end C  exit $code"
            sleep "$gap"
            stop_sampler

            idle_w=""; run_w=""
            if [ "$meter" = 1 ]; then
                read -r -p "     USB meter, idle W (enter to skip): " idle_w
                read -r -p "     USB meter, W during the run (enter to skip): " run_w
            fi
            echo "$start,$end,$seconds,$session,\"$device\",$name,$threads,$repeat,${limit:-all},$code,$temp_start,$temp_end,$idle_w,$run_w,$(basename "$folder")" >> "$SESSIONS"
            if [ "$code" -eq 0 ]; then ok=$((ok + 1)); else failed+=("$name t$threads r$repeat (exit $code)"); fi
        done
    done
done

echo
echo "[3/3] summary, session '$session': $ok of $total runs finished, ${#failed[@]} failed"
for item in ${failed[@]+"${failed[@]}"}; do echo "      failed: $item"; done
echo "      one folder per run in $RESULTS/, one row per run in $SESSIONS"
echo "      next, on the desktop: fetch $RESULTS/ into out/results/<host>/, then python 5_collect.py"
[ "${#failed[@]}" -eq 0 ]
