#!/usr/bin/env bash
# Benchmark sessions on the Pi. Each session is a fixed set of util/pi_identify.py runs.
# Run this ON the device, from the project folder.
#
#   scripts/pi_bench.sh smoke   [bundle ...]    does everything load and run?   10 photos, 4 threads, once
#   scripts/pi_bench.sh main    [bundle ...]    the report numbers              all photos, 4 threads, 3 runs in a row per model
#   scripts/pi_bench.sh threads [bundle ...]    1 / 2 / 4 threads               50 photos, 3 runs in a row per setting
#   scripts/pi_bench.sh demo    BUNDLE [n]      the process, step by step       n random photos (default 3), for the video
#   scripts/pi_bench.sh mixed   [bundle ...]    boxing and cropping on mixed photos (util/pi_identify_mixed.py, bundles in data/pi_mixed/); all photos, 4 threads, once
#
# Options, after the session name:
#   --gap SECONDS     also wait this long between runs (default 0: the temperature wait is the cooldown)
#   --repeats N       runs in a row per model and thread count (main, threads: 3 unless given)
#   --meter           stop after each run to type in the USB meter reading (off: runs go through unattended,
#                     for a video of the meter)
#   --cool DEGREES    before each run, wait until the CPU is at or below this temperature (default 55; gives up
#                     after 10 minutes and runs anyway; 0 = no wait)
#
# No bundle named = every bundle in data/pi/. Example: scripts/pi_bench.sh main --gap 60 data/pi/efficientnet_b0
# The pick uses proto + nn; every run also compares all three rules x 1 / 2 / 3 photos (comparison.csv).
#
# Writes, next to what pi_identify.py writes in results/pi/:
#   results/pi/logs/<session>__<bundle>__t<threads>__r<repeat>__<time>.log    everything the run printed, start and end time
#   results/pi/logs/<the same>.stats.csv     every 2 s, from before to after the run: time, CPU temperature and
#                                            frequency, load, free memory, the run's memory, throttled flags, chip power
#   results/pi/sessions.csv                  one row per run: start, end, seconds, settings, exit code, W, note
#   results/pi/logs/session__<session>__<time>.log    the whole session as it appeared on screen, and the
#                                            system's state at its start (kernel, memory, power chip readout)
#
# For a video of the power meter: each run is announced in a banner with the clock, then sits idle (10 s in
# main / threads), prints START with the time, runs, prints END with the time, and sits idle again.
# Timing over the runs of one model: every run's summary.json has mean / p50 / p95 per stage; the repeats give the spread.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PY="${VENV_DIR:-$HOME/litert-venv}/bin/python"      # made by scripts/pi_gen5_litert.sh
SCORING="proto+nn"
SCRIPT="util/pi_identify.py"        # the mixed session swaps these three
BUNDLE_ROOT="data/pi"
BUNDLE_FILE="bundle.json"
LOGS="results/pi/logs"
SESSIONS="results/pi/sessions.csv"

usage() {
    sed -n '2,32p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
    exit 1
}

temp() {
    if [ -r /sys/class/thermal/thermal_zone0/temp ]; then
        awk '{printf "%.1f", $1 / 1000}' /sys/class/thermal/thermal_zone0/temp
    else
        echo "?"
    fi
}

now() { date '+%Y-%m-%d %H:%M:%S'; }

# Board power from the Pi 5 power chip, in W: sum of volts x amps over its rails. Empty when vcgencmd cannot say.
# Measured on the board side of the supply, so it need not equal a USB meter: a second trace, not the reported figure.
pmic_watts() {
    command -v vcgencmd > /dev/null || return 0
    vcgencmd pmic_read_adc 2> /dev/null | awk '
        { split($2, kv, "="); value = kv[2] + 0; rail = $1 }
        rail ~ /_A$/ { sub(/_A$/, "", rail); amps[rail] = value }
        rail ~ /_V$/ { sub(/_V$/, "", rail); volts[rail] = value }
        END { for (rail in amps) if (rail in volts) watts += amps[rail] * volts[rail]; if (watts > 0) printf "%.3f", watts }'
}

# sample_stats FILE: one line every SAMPLE_SECONDS until killed
SAMPLE_SECONDS=2
sample_stats() {
    local file="$1" pid rss
    echo "time,epoch,cpu_temp_c,cpu_khz,load_1min,mem_available_mb,python_rss_mb,throttled,pmic_w" > "$file"
    while true; do
        pid="$(pgrep -f "$SCRIPT" | head -n 1)"
        rss=""
        [ -n "$pid" ] && rss="$(awk '/^VmRSS:/ {printf "%.0f", $2 / 1024}' "/proc/$pid/status" 2> /dev/null)"
        echo "$(now),$(date +%s),$(temp),$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq 2> /dev/null),$(cut -d' ' -f1 /proc/loadavg),$(awk '/^MemAvailable:/ {printf "%.0f", $2 / 1024}' /proc/meminfo),$rss,$(vcgencmd get_throttled 2> /dev/null | cut -d= -f2),$(pmic_watts)" >> "$file"
        sleep "$SAMPLE_SECONDS"
    done
}

banner() {      # banner LINE [LINE ...]: hard to miss in a recording
    echo
    echo "########################################################################"
    local line
    for line in "$@"; do
        echo "#  $line"
    done
    echo "########################################################################"
}

idle() {        # idle SECONDS WHY: wait, with the clock printed, so the meter shows a flat stretch
    local seconds="$1" why="$2"
    [ "$seconds" -gt 0 ] || return 0
    echo "     $(now)  idle ${seconds}s ($why), cpu $(temp) C"
    sleep "$seconds"
}

cool_to() {     # cool_to DEGREES: wait until the CPU is at or below this temperature; after 10 minutes, carry on
    local limit="$1" waited=0
    while awk -v t="$(temp)" -v l="$limit" 'BEGIN { exit !(t + 0 > l + 0) }'; do
        if [ "$waited" -ge 600 ]; then
            echo "     $(now)  still at $(temp) C after ${waited}s, above $limit C: running anyway"
            return 0
        fi
        echo "     $(now)  cooling: cpu $(temp) C, waiting for $limit C (${waited}s so far)"
        sleep 5
        waited=$((waited + 5))
    done
    echo "     $(now)  cool: cpu $(temp) C, at or below $limit C after ${waited}s"
}

SAMPLER=""
stop_sampler() {
    [ -n "$SAMPLER" ] && kill "$SAMPLER" 2> /dev/null && wait "$SAMPLER" 2> /dev/null
    SAMPLER=""
}
trap stop_sampler EXIT

# run_session NAME LIMIT REPEAT_LIMIT THREADS REPEATS IDLE COOLDOWN POWER
#   LIMIT "" = all photos; REPEAT_LIMIT = photos in runs after the first ("" = same as LIMIT);
#   THREADS e.g. "1 2 4"; IDLE = quiet seconds right before and after each run;
#   COOLDOWN = further seconds between runs; POWER 1 = ask for the USB meter reading
run_session() {
    local session="$1" limit="$2" repeat_limit="$3" threads_all="$4" repeats="$5" idle_s="$6" cooldown="$7" power="$8"
    repeats="${REPEATS_GIVEN:-$repeats}"
    [ "$METER_GIVEN" = 1 ] || power=0
    cooldown="${GAP_GIVEN:-$cooldown}"
    local thread_list
    read -r -a thread_list <<< "$threads_all"
    local total=$(( ${#BUNDLES[@]} * ${#thread_list[@]} * repeats ))
    mkdir -p "$LOGS"
    local session_log="$LOGS/session__${session}__$(date +%Y%m%d-%H%M%S).log"
    exec > >(tee "$session_log") 2>&1          # the whole session, as it appears on screen
    [ -f "$SESSIONS" ] || echo "start,end,seconds,session,device,bundle,threads,repeat,limit,scoring,exit,temp_start_c,temp_end_c,idle_w,run_w,note,log,stats" > "$SESSIONS"

    local device
    device="$(tr -d '\0' < /proc/device-tree/model 2>/dev/null || hostname)"
    echo "[1/3] session '$session' on $device, $(now), cpu $(temp) C, $("$PY" --version 2>&1)"
    echo "      bundles (${#BUNDLES[@]}): ${BUNDLES[*]}"
    echo "      photos: ${limit:-all}${repeat_limit:+ (runs after the first: $repeat_limit)}   threads: $threads_all   runs in a row: $repeats   idle before / after each run: ${idle_s}s   between runs: ${cooldown}s   cool to: $([ -n "$COOL_GIVEN" ] && echo "$COOL_GIVEN C before each run" || echo "not asked")   meter readings: $([ "$power" = 1 ] && echo asked || echo no)"
    echo "      $total runs; logs and stats (one line per ${SAMPLE_SECONDS}s) -> $LOGS/, one row per run -> $SESSIONS"
    echo "      throttled flags now: $(vcgencmd get_throttled 2> /dev/null || echo 'vcgencmd not available')   chip power now: $(pmic_watts) W"

    echo "      session log: $session_log"
    echo "      system at the start:"
    {
        echo "kernel: $(uname -srm)"
        echo "uptime: $(uptime)"
        echo "governor: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2> /dev/null)"
        free -m
        df -h . | tail -n 1
        if command -v vcgencmd > /dev/null; then
            echo "vcgencmd get_throttled: $(vcgencmd get_throttled 2>&1)"
            echo "vcgencmd measure_temp: $(vcgencmd measure_temp 2>&1)"
            echo "vcgencmd pmic_read_adc (the raw readout behind the chip power column):"
            vcgencmd pmic_read_adc 2>&1
        fi
    } | sed 's/^/        /'

    local note="" idle_w=""
    read -r -p "      note for this session, e.g. fan, meter, what else is plugged in (enter to skip): " note
    note="${note//\"/\'}"
    if [ "$power" = 1 ]; then
        read -r -p "      meter reading now, device idle, in W (enter to skip): " idle_w
    fi

    echo "[2/3] running"
    local ok=0 number=0 failed=()
    local bundle name threads repeat stamp log stats temp_start temp_end code run_w cmd start end t0 seconds run_limit
    for bundle in "${BUNDLES[@]}"; do
        name="$(basename "$bundle")"
        for threads in "${thread_list[@]}"; do
            for repeat in $(seq 1 "$repeats"); do
                number=$((number + 1))
                stamp="$(date +%Y%m%d-%H%M%S)"
                log="$LOGS/${session}__${name}__t${threads}__r${repeat}__${stamp}.log"
                stats="${log%.log}.stats.csv"
                cmd=("$PY" -u "$SCRIPT" "$bundle" --scoring "$SCORING" --threads "$threads" -q)
                run_limit="$limit"
                [ "$repeat" -gt 1 ] && [ -n "$repeat_limit" ] && run_limit="$repeat_limit"
                [ -n "$run_limit" ] && cmd+=(--limit "$run_limit")
                [ "$COOL_GIVEN" != 0 ] && cool_to "$COOL_GIVEN"

                banner "RUN $number of $total   session: $session   device: $device" \
                       "model: $name   threads: $threads   run $repeat of $repeats for this setting   photos: ${run_limit:-all}" \
                       "$(now)   next: ${idle_s}s idle, then the run"
                echo "     ${cmd[*]}"
                echo "     log: $log"
                echo "     stats: $stats"
                sample_stats "$stats" &
                SAMPLER=$!
                idle "$idle_s" "before run $number"

                temp_start="$(temp)"
                start="$(now)"
                t0="$(date +%s)"
                echo "     >>> START run $number ($name, $threads threads)  $start  cpu $temp_start C"
                { echo "run $number of $total, session $session, $name, $threads threads, repeat $repeat"; echo "start: $start"; } > "$log"
                "${cmd[@]}" 2>&1 | tee -a "$log"
                code="${PIPESTATUS[0]}"
                end="$(now)"
                seconds=$(( $(date +%s) - t0 ))
                temp_end="$(temp)"
                echo "end: $end (${seconds}s, exit $code)" >> "$log"
                echo "     <<< END   run $number ($name, $threads threads)  $end  ${seconds}s  cpu $temp_end C  exit $code"

                idle "$idle_s" "after run $number"
                stop_sampler
                echo "     stats: $(( $(wc -l < "$stats") - 1 )) samples in $stats"
                run_w=""
                if [ "$power" = 1 ]; then
                    read -r -p "     meter reading during the run, in W (enter to skip): " run_w
                fi
                echo "$start,$end,$seconds,$session,\"$device\",$name,$threads,$repeat,${run_limit:-all},$SCORING,$code,$temp_start,$temp_end,$idle_w,$run_w,\"$note\",$log,$stats" >> "$SESSIONS"
                if [ "$code" -eq 0 ]; then
                    ok=$((ok + 1))
                else
                    failed+=("$name t$threads r$repeat (exit $code)")
                    echo "     !! run failed with exit code $code; carrying on"
                fi
                if [ "$number" -lt "$total" ]; then
                    idle "$cooldown" "between runs"
                fi
            done
        done
    done

    banner "SESSION '$session' DONE   $(now)   $ok of $total runs finished, ${#failed[@]} failed"
    echo "[3/3] summary, session '$session': $ok of $total runs finished, ${#failed[@]} failed"
    local item
    for item in ${failed[@]+"${failed[@]}"}; do
        echo "      failed: $item"
    done
    echo "      rows added to $SESSIONS; logs and stats in $LOGS/; this session: $session_log"
    echo "      next, on the laptop: scripts/fetch_pi.sh, then util/pi_collect.py"
    [ "${#failed[@]}" -eq 0 ]
}

[ "$#" -ge 1 ] || usage
session="$1"
shift

if [ ! -x "$PY" ]; then
    echo "no Python at $PY: run scripts/pi_gen5_litert.sh first" >&2
    exit 1
fi
# Before any run: every package pi_identify.py imports, so a missing one stops here and not 16 runs later
if ! "$PY" -c "import numpy, PIL; from ai_edge_litert.interpreter import Interpreter" 2> /tmp/pi_bench_import.$$; then
    echo "a package is missing from $(dirname "$(dirname "$PY")"):" >&2
    tail -n 1 /tmp/pi_bench_import.$$ >&2
    echo "fix: scripts/pi_gen5_litert.sh (installs what is missing), or $(dirname "$PY")/pip install ai-edge-litert numpy pillow" >&2
    rm -f /tmp/pi_bench_import.$$
    exit 1
fi
rm -f /tmp/pi_bench_import.$$

# demo: no log, no sessions.csv row; each photo shows its steps, the five closest members and the pick
if [ "$session" = demo ]; then
    [ "$#" -ge 1 ] || usage
    count="${2:-3}"
    echo "demo: $count random photos from $1, proto + nn, 4 threads, 3 s between photos"
    exec "$PY" -u util/pi_identify.py "$1" --scoring "$SCORING" --threads 4 --demo --sample "$count" --pause 3
fi

if [ "$session" = mixed ]; then
    SCRIPT="util/pi_identify_mixed.py"
    BUNDLE_ROOT="data/pi_mixed"
    BUNDLE_FILE="mixed.json"
fi

# Options, then bundles
GAP_GIVEN=""
REPEATS_GIVEN=""
METER_GIVEN=0
COOL_GIVEN=55         # the cooldown between runs: wait for this temperature, no fixed pause
BUNDLES=()
while [ "$#" -gt 0 ]; do
    case "$1" in
        --gap)     GAP_GIVEN="${2:?--gap needs a number of seconds}"; shift 2 ;;
        --repeats) REPEATS_GIVEN="${2:?--repeats needs a number}"; shift 2 ;;
        --meter)   METER_GIVEN=1; shift ;;
        --cool)    COOL_GIVEN="${2:?--cool needs a temperature in C}"; shift 2 ;;
        -*)        echo "unknown option $1" >&2; usage ;;
        *)         BUNDLES+=("$1"); shift ;;
    esac
done
if [ "${#BUNDLES[@]}" -gt 0 ]; then
    :
else
    BUNDLES=()
    for dir in "$BUNDLE_ROOT"/*/; do
        [ -f "$dir/$BUNDLE_FILE" ] && BUNDLES+=("${dir%/}")
    done
fi
if [ "${#BUNDLES[@]}" -eq 0 ]; then
    echo "no bundle found in $BUNDLE_ROOT/: pack on helena (util/pi_pack.py, or util/pi_pack_mixed.py for mixed) and rsync it here" >&2
    exit 1
fi

#                        name     photos  later runs  threads  runs  idle  between  meter (with --meter)
case "$session" in
    smoke)   run_session smoke    10      ""          "4"      1     2     3        0 ;;
    main)    run_session main     ""      ""          "4"      3     10    0        1 ;;
    threads) run_session threads  50      ""          "1 2 4"  3     10    0        1 ;;
    mixed)   run_session mixed    ""      ""          "4"      1     10    0        1 ;;
    *)       usage ;;
esac
