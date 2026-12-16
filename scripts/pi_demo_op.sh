#!/usr/bin/env bash
# The operating-point demo in one go: both picks on one single-member photo and one mixed photo, then the sheets.
#
#   scripts/pi_demo_op.sh run [--single PHOTO] [--mixed PHOTO] [--pause S] [--sheets]    ON the device
#   scripts/pi_demo_op.sh sheets FOLDER                                       anywhere with pillow: rebuild the sheets
#   scripts/pi_demo_op.sh open [--no-fetch]                                   on the laptop: fetch, then open the newest sheets
#
# run, four identifications (proto + nn, 4 threads):
#   single photo, whole frame, curated gallery   plantnet_vits-dyn, mobilenet_v3_small     util/pi_identify.py --demo
#   mixed photo, boxes, full gallery             plantnet_vits-dyn (patch head), mobilenet_v3_small (tiles)   util/pi_demo.py
# PHOTO is a file name from the bundle's queries.csv. --pause: seconds between the four runs (default 2).
# The sheets are made on the laptop (scripts/demo.sh); --sheets makes them on the device as well.
#
# Writes results/pi/demo_op/<time>/ :
#   log__<kind>__<bundle>.log        what each run printed
#   sheet__single__<photo>.jpg       the photo, the top five and their scores, one row per model
#   sheet__mixed__<photo>.jpg        the photo with its boxes, the top five and their scores, one row per model
#   runs.tsv                         kind, bundle, photo, log (read by the sheets step)
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PY="${VENV_DIR:-$HOME/litert-venv}/bin/python"      # made by scripts/pi_gen5_litert.sh
[ -x "$PY" ] || PY="$(command -v python3)"           # sheets / open: any python with pillow

SINGLE_PHOTO="2026_11_20_IMG_2849_strawb3.jpg"
MIXED_PHOTO="2026_11_20_IMG_2821_hhock_iris.jpg"
PAUSE=2
SHEETS=0
ACCURACY="plantnet_vits-dyn"        # the report's pick for accuracy
EFFICIENCY="mobilenet_v3_small"     # the report's pick for efficiency

usage() {
    sed -n '2,19p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
    exit 1
}

temp() {
    if [ -r /sys/class/thermal/thermal_zone0/temp ]; then
        awk '{printf "%.1f", $1 / 1000}' /sys/class/thermal/thermal_zone0/temp
    else
        echo "?"
    fi
}

# The scripts draw photos by seed: find the seed that draws this one photo. Prints "index total seed"
find_seed() {
    "$PY" - "$1" "$2" << 'PYEOF'
import csv
import sys

import numpy as np

bundle, wanted = sys.argv[1], sys.argv[2]
with open(f"{bundle}/queries.csv", newline="") as f:
    names = [row["image"].split("/")[-1] for row in csv.DictReader(f)]
if wanted not in names:
    sys.exit(f"{wanted} is not in {bundle}/queries.csv ({len(names)} photos)")
index = names.index(wanted)
for seed in range(100000):
    if int(np.random.default_rng(seed).choice(len(names), size=1, replace=False)[0]) == index:
        print(index, len(names), seed)
        break
else:
    sys.exit(f"no seed under 100000 draws photo {index} of {len(names)}")
PYEOF
}

# One sheet per kind from a run's folder, and the results table
make_sheets() {
    "$PY" - "$1" << 'PYEOF'
import csv
import re
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

folder = Path(sys.argv[1])
GAP, PANEL, ROW_H = 16, 660, 640


def font(size):
    try:
        return ImageFont.load_default(size=size)
    except Exception:                           # older Pillow: one fixed small font
        return ImageFont.load_default()


def read_log(path):
    # the steps, the candidates and the total, as the two demo scripts print them
    run = {"steps": [], "top": [], "total": None, "boxes": ""}
    for line in path.read_text(errors="replace").splitlines():
        step = re.match(r"\s+step (\d)\s+(.*?)\s+(\d+\.\d) ms\s*$", line)
        if step:
            run["steps"].append((step[1], step[2], float(step[3])))
        place = re.match(r"\s+\d+\. (\S+)\s+(-?\d+\.\d+)\s+#+(.*)", line)
        if place:
            run["top"].append((place[1], float(place[2]), "<-" in place[3]))
        total = re.search(r"total (\d+\.\d) ms", line)
        if total:
            run["total"] = float(total[1])
        boxes = re.search(r"box the plants \(([\w-]+)\): (\d+) box", line)
        if boxes:
            run["boxes"] = f"{boxes[1]}, {boxes[2]} box(es)"
    return run


def score_panel(run, title, height, legend):
    # the top five as text: name, score, a bar; green = a member that is in the photo
    panel = Image.new("RGB", (PANEL, height), "white")
    draw = ImageDraw.Draw(panel)
    draw.text((GAP, GAP), title, fill="black", font=font(26))
    sub = (run["boxes"] + "   " if run["boxes"] else "") + (f"total {run['total']:.0f} ms" if run["total"] else "")
    draw.text((GAP, GAP + 40), sub, fill="black", font=font(20))
    low = min((s for _, s, _ in run["top"]), default=0.0)
    high = max((s for _, s, _ in run["top"]), default=1.0)
    y = GAP + 100
    for number, (member, score, right) in enumerate(run["top"], start=1):
        color = "green" if right else "black"
        draw.text((GAP, y), f"{number}. {member}", fill=color, font=font(24))
        draw.text((GAP + 300, y), f"{score:.3f}", fill=color, font=font(24))
        bar = 30 + 150 * (score - low) / (high - low + 1e-9)
        draw.rectangle([GAP + 410, y + 6, GAP + 410 + bar, y + 24], fill=color)
        y += 46
    draw.text((GAP, y + 12), legend, fill="green", font=font(18))
    return panel


def stack(rows, out_file):
    width = max(row.width for row in rows) + 2 * GAP
    sheet = Image.new("RGB", (width, sum(row.height for row in rows) + GAP * (len(rows) + 1)), "white")
    y = GAP
    for row in rows:
        sheet.paste(row, (GAP, y))
        y += row.height + GAP
    sheet.save(out_file, quality=90)
    return sheet.size


with open(folder / "runs.tsv", newline="") as f:
    runs = list(csv.DictReader(f, delimiter="\t"))
print(f"      {len(runs)} run(s) listed in {folder / 'runs.tsv'}")

made, missing = 0, 0
rows_of = {}
for r in runs:
    r.update(read_log(folder / r["log"]))
    stem = Path(r["photo"]).stem
    if r["kind"] == "single":
        # the plain photo from the bundle; the device's candidate sheet only when the bundle is not here
        found = sorted(Path("data/pi", r["bundle"], "images").rglob(r["photo"]))
        picture = found[0] if found else folder / "demo" / f"{r['bundle']}__{stem}.jpg"
    else:
        found = sorted(folder.glob(f"{r['bundle']}__{stem}__*.jpg"))
        picture = found[0] if found else folder / f"{r['bundle']}__{stem}__missing.jpg"
    if not picture.exists():
        print(f"      {r['kind']} {r['bundle']}: no picture ({picture.name}), left off its sheet")
        missing += 1
        continue
    image = Image.open(picture).convert("RGB")
    image = ImageOps.contain(image, (2 * ROW_H, ROW_H))
    row = Image.new("RGB", (image.width + PANEL, ROW_H), "white")
    row.paste(image, (0, 0))
    legend = "green: in the photo" if r["kind"] == "mixed" else "green: the right member"
    row.paste(score_panel(r, r["bundle"], ROW_H, legend), (image.width, 0))
    image = row
    rows_of.setdefault((r["kind"], stem), []).append(image)
    print(f"      {r['kind']} {r['bundle']}: {picture.name}, {len(r['top'])} candidates read from {r['log']}")

for (kind, stem), rows in rows_of.items():
    out_file = folder / f"sheet__{kind}__{stem}.jpg"
    size = stack(rows, out_file)
    made += 1
    print(f"      sheet: {out_file} ({len(rows)} row(s), {size[0]} x {size[1]} px)")

print("\nresults returned:")
for r in runs:
    print(f"  {r['kind']:6s} {r['bundle']:20s} {r['photo']}" + (f"   boxer: {r['boxes']}" if r["boxes"] else ""))
    for number, what, ms in r["steps"]:
        print(f"      step {number}  {what[:70]:70s} {ms:8.1f} ms")
    for number, (member, score, right) in enumerate(r["top"], start=1):
        print(f"      {number}. {member:14s} {score:7.3f}" + ("   <- in the photo" if right else ""))
    hits = sum(right for _, _, right in r["top"])
    total = f"{r['total']:.1f} ms" if r["total"] else "no total found"
    print(f"      {hits} right member(s) in the top {len(r['top'])}; total {total}")
print(f"\nsheets: {made} made, {missing} picture(s) missing, in {folder}")
PYEOF
}

mode="${1:-}"
[ -n "$mode" ] || usage
shift

case "$mode" in
sheets)
    [ $# -eq 1 ] && [ -f "${1%/}/runs.tsv" ] || usage
    echo "sheets from ${1%/}"
    make_sheets "${1%/}"
    ;;
open)
    if [ "${1:-}" != "--no-fetch" ]; then
        echo "[1/2] fetch: scripts/fetch_pi.sh"
        scripts/fetch_pi.sh || echo "      fetch failed: opening what is already here"
    else
        echo "[1/2] fetch skipped (--no-fetch)"
    fi
    newest=$(find results/pi -type f -path '*/demo_op/*' -name 'runs.tsv' -printf '%h\n' 2> /dev/null \
        | awk -F/ '{print $NF, $0}' | sort | tail -1 | cut -d' ' -f2-)
    if [ -z "$newest" ]; then
        echo "[2/2] no demo run found under results/pi/"
        exit 1
    fi
    mapfile -t sheets < <(find "$newest" -maxdepth 1 -name 'sheet__*.jpg' | sort)
    echo "[2/2] newest run: $newest, ${#sheets[@]} sheet(s)"
    for sheet in "${sheets[@]}"; do
        echo "      $sheet"
        if command -v xdg-open > /dev/null; then xdg-open "$sheet" > /dev/null 2>&1 & fi
    done
    command -v xdg-open > /dev/null || echo "      xdg-open not found: open them by hand"
    echo "done: ${#sheets[@]} sheet(s) from $newest"
    ;;
run)
    while [ $# -gt 0 ]; do
        case "$1" in
        --single) SINGLE_PHOTO="$2"; shift 2 ;;
        --mixed) MIXED_PHOTO="$2"; shift 2 ;;
        --pause) PAUSE="$2"; shift 2 ;;
        --sheets) SHEETS=1; shift ;;
        *) usage ;;
        esac
    done
    out="results/pi/demo_op/$(date '+%Y%m%d-%H%M%S')"

    echo "[1/7] demo of the two operating points on $(hostname), cpu $(temp) C, $(date '+%H:%M:%S')"
    echo "      accuracy pick:   $ACCURACY"
    echo "      efficiency pick: $EFFICIENCY"
    echo "      single photo: $SINGLE_PHOTO (whole frame, curated gallery)"
    echo "      mixed photo:  $MIXED_PHOTO (boxes, full gallery)"
    echo "      pictures, logs and sheets -> $out/"
    problems=0
    for need in "data/pi/$ACCURACY/model.tflite" "data/pi/$EFFICIENCY/model.tflite" \
        "data/pi_mixed/$ACCURACY/patches.tflite" "data/pi_mixed/$ACCURACY/patch_head.npz" "data/pi_mixed/$EFFICIENCY/model.tflite"; do
        if [ -f "$need" ]; then
            echo "      found   $need"
        else
            echo "      MISSING $need"
            problems=$((problems + 1))
        fi
    done
    for bundle in "$ACCURACY" "$EFFICIENCY"; do
        [ -d "data/pi/$bundle/members" ] || echo "      note: data/pi/$bundle/members/ is not here: the single sheet shows empty frames for the candidates (repack with util/pi_pack.py)"
    done
    if [ "$problems" -gt 0 ]; then
        echo "      $problems file(s) missing: copy the bundles here first (scripts/sync.sh)"
        exit 1
    fi
    mkdir -p "$out"
    printf 'kind\tbundle\tphoto\tlog\n' > "$out/runs.tsv"

    echo "[2/7] the seed that draws each photo"
    declare -A seed
    for pair in "single|data/pi/$ACCURACY|$SINGLE_PHOTO" "single|data/pi/$EFFICIENCY|$SINGLE_PHOTO" \
        "mixed|data/pi_mixed/$ACCURACY|$MIXED_PHOTO" "mixed|data/pi_mixed/$EFFICIENCY|$MIXED_PHOTO"; do
        IFS='|' read -r kind dir photo <<< "$pair"
        if ! found=$(find_seed "$dir" "$photo"); then
            echo "      $dir: no seed for $photo, stopping"
            exit 1
        fi
        read -r index total s <<< "$found"
        seed["$dir"]="$s"
        echo "      $dir: $photo is photo $index of $total -> seed $s"
    done

    # one run: step label, kind, bundle, photo, then the command
    failed=0
    step=3
    one_run() {
        local kind="$1" bundle="$2" photo="$3"
        shift 3
        local log="log__${kind}__${bundle}.log"
        echo
        echo "[$step/7] $kind photo, $bundle: $photo (cpu $(temp) C)"
        echo "      command: $*"
        "$@" 2>&1 | tee "$out/$log"
        local status=${PIPESTATUS[0]}
        if [ "$status" -ne 0 ]; then
            echo "      stopped with exit code $status; log: $out/$log"
            failed=$((failed + 1))
        elif ! grep -q "${photo%.*}" "$out/$log"; then
            echo "      warning: $photo does not show up in the output; log: $out/$log"
        fi
        printf '%s\t%s\t%s\t%s\n' "$kind" "$bundle" "$photo" "$log" >> "$out/runs.tsv"
        step=$((step + 1))
        sleep "$PAUSE"
    }

    for bundle in "$ACCURACY" "$EFFICIENCY"; do
        one_run single "$bundle" "$SINGLE_PHOTO" "$PY" -u util/pi_identify.py "data/pi/$bundle" --scoring proto+nn --threads 4 \
            --demo --sample 1 --seed "${seed[data/pi/$bundle]}" --out "$out"
    done
    one_run mixed "$ACCURACY" "$MIXED_PHOTO" "$PY" -u util/pi_demo.py "data/pi_mixed/$ACCURACY" --boxer head --threads 4 \
        --sample 1 --seed "${seed[data/pi_mixed/$ACCURACY]}" --out "$out"
    one_run mixed "$EFFICIENCY" "$MIXED_PHOTO" "$PY" -u util/pi_demo.py "data/pi_mixed/$EFFICIENCY" --boxer tiles --threads 4 \
        --sample 1 --seed "${seed[data/pi_mixed/$EFFICIENCY]}" --out "$out"

    echo
    if [ "$SHEETS" -eq 1 ]; then
        echo "[7/7] sheets and results"
        make_sheets "$out" || failed=$((failed + 1))
    else
        echo "[7/7] sheets: left for the laptop (--sheets makes them here too)"
    fi

    echo
    echo "done: 4 runs, $failed failed, $(find "$out" -maxdepth 1 -name 'sheet__*.jpg' | wc -l) sheet(s) in $out/, cpu $(temp) C"
    echo "next, on the laptop: scripts/demo.sh"
    [ "$failed" -eq 0 ]
    ;;
*)
    usage
    ;;
esac
