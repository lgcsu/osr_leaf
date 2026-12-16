#!/usr/bin/env bash
# Everything left to run on a Pi, in sequence: the gap fills (scripts/fill_gaps.sh), then the QAT bundles
# (scripts/qat_run.sh). Run this ON a Pi, from the project folder. Each stage skips what already has its runs,
# so it can be stopped and started again.
#
#   scripts/pi_all.sh                          all five stages: main, full, threads, mixed, qat
#   scripts/pi_all.sh main qat                 only these stages, in the order given
#   scripts/pi_all.sh --plan                   show what would run; runs nothing
#
# Options:
#   --cool DEGREES    wait for the CPU to reach this before each run (default 55, as in the main runs; 0 = off)
#   --gap SECONDS     pause between runs inside a stage (default: pi_bench.sh's own, 10 s)
#   --rest SECONDS    pause between stages (default 60)
#   --note TEXT       the session note for every stage, so nothing stops to ask (default: "pi_all, unattended")
#   --meter           type in the USB meter reading after each run. Interactive: the note is asked per stage too
#   --repeats N       runs in a row per model (default: pi_bench.sh's own, 3)
# Knob: MORE=1 adds fill_gaps.sh's extra variants.
#
# Without --meter, power (W, J) comes from a video of the meter, as before: every run prints START and END times.
# Everything printed also goes to results/pi/logs/pi_all__<time>.log.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

usage() {
    sed -n '2,20p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
    exit 1
}

temp() { awk '{printf "%.1f", $1 / 1000}' /sys/class/thermal/thermal_zone0/temp 2> /dev/null || echo "?"; }
now() { date '+%Y-%m-%d %H:%M:%S'; }

COOL=55
GAP=""
REST=60
NOTE="pi_all, unattended"
METER=0
REPEATS=""
PLAN=0
STAGES=()
while [ "$#" -gt 0 ]; do
    case "$1" in
        --cool)    COOL="${2:?--cool needs a temperature in C}"; shift 2 ;;
        --gap)     GAP="${2:?--gap needs a number of seconds}"; shift 2 ;;
        --rest)    REST="${2:?--rest needs a number of seconds}"; shift 2 ;;
        --note)    NOTE="${2:?--note needs some text}"; shift 2 ;;
        --repeats) REPEATS="${2:?--repeats needs a number}"; shift 2 ;;
        --meter)   METER=1; shift ;;
        --plan)    PLAN=1; shift ;;
        main|full|threads|mixed|qat) STAGES+=("$1"); shift ;;
        *)         echo "unknown stage or option: $1" >&2; usage ;;
    esac
done
[ "${#STAGES[@]}" -gt 0 ] || STAGES=(main full threads mixed qat)

if [ "$PLAN" = 1 ]; then
    echo "plan on $(hostname): stages ${STAGES[*]}; nothing is run"
    scripts/fill_gaps.sh list
    scripts/qat_run.sh list
    exit 0
fi

if ! grep -qi raspberry /proc/device-tree/model 2> /dev/null && [ "${FORCE:-0}" != 1 ]; then
    echo "this runs on a Pi; this is $(hostname). Run it there, or set FORCE=1." >&2
    exit 1
fi

# Options handed to pi_bench.sh through the stage scripts
PASS=()
[ "$COOL" != 0 ] && PASS+=(--cool "$COOL")
[ -n "$GAP" ] && PASS+=(--gap "$GAP")
[ -n "$REPEATS" ] && PASS+=(--repeats "$REPEATS")
[ "$METER" = 1 ] && PASS+=(--meter)

mkdir -p results/pi/logs
LOG="results/pi/logs/pi_all__$(date +%Y%m%d-%H%M%S).log"
exec > >(tee "$LOG") 2>&1

echo "[1/3] pi_all on $(tr -d '\0' < /proc/device-tree/model 2> /dev/null || hostname), $(now), cpu $(temp) C"
echo "      stages (${#STAGES[@]}): ${STAGES[*]}"
echo "      options for pi_bench.sh: ${PASS[*]:-none}   rest between stages: ${REST}s   MORE=${MORE:-0}"
if [ "$METER" = 1 ]; then
    echo "      --meter: each stage asks for its note and each run for its reading"
else
    echo "      note for every stage: \"$NOTE\""
fi
echo "      log: $LOG"

# run_stage NAME: one stage through its own script. Unattended: the note is fed to every prompt.
run_stage() {
    local name="$1" cmd
    case "$name" in
        qat) cmd=(scripts/qat_run.sh bench) ;;
        *)   cmd=(scripts/fill_gaps.sh bench "$name") ;;
    esac
    cmd+=(${PASS[@]+"${PASS[@]}"})
    echo "      ${cmd[*]}"
    if [ "$METER" = 1 ]; then
        "${cmd[@]}"
        return $?
    fi
    yes "$NOTE" 2> /dev/null | "${cmd[@]}"
    return "${PIPESTATUS[1]}"
}

echo "[2/3] running"
started="$(date +%s)"
number=0
ok=()
failed=()
for stage in "${STAGES[@]}"; do
    number=$((number + 1))
    echo
    echo "################ STAGE $number of ${#STAGES[@]}: $stage   $(now)   cpu $(temp) C"
    t0="$(date +%s)"
    if run_stage "$stage"; then
        ok+=("$stage")
        echo "################ stage $stage done in $(( $(date +%s) - t0 )) s, cpu $(temp) C"
    else
        failed+=("$stage")
        echo "################ stage $stage had failures after $(( $(date +%s) - t0 )) s; carrying on"
    fi
    if [ "$number" -lt "${#STAGES[@]}" ] && [ "$REST" -gt 0 ]; then
        echo "      $(now)  resting ${REST}s before the next stage"
        sleep "$REST"
    fi
done

echo
echo "[3/3] summary: ${#STAGES[@]} stages in $(( $(date +%s) - started )) s: ${#ok[@]} clean (${ok[*]:-none}), ${#failed[@]} with failures (${failed[*]:-none})"
echo "      runs recorded: $(( $(wc -l < results/pi/sessions.csv 2> /dev/null || echo 1) - 1 )) rows in results/pi/sessions.csv; cpu now $(temp) C"
echo "      log: $LOG"
echo "      next, on the laptop: scripts/fill_gaps.sh collect   (or scripts/qat_run.sh collect: the same two steps)"
[ "${#failed[@]}" -eq 0 ]
