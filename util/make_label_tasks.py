#!/usr/bin/env python3
"""Prepare the labeled photos for box annotation in Label Studio (see scripts/labelstudio.sh).

For every chosen photo in img_processing/full/<area>/ this writes

    <LS_HOME>/files/leaf/<area>/<same name>.jpg    a downsized copy with the phone's rotation baked in

and then, once,

    <LS_HOME>/leaf_tasks.json     one Label Studio task per copy
    <LS_HOME>/leaf_config.xml     the labeling config

Each task carries the members named in the photo's file name, and the config tells Label Studio to offer
exactly those as the box labels for that image ("dynamic labels"). So a photo tagged aspen6_kale_rad1 shows
three labels on the first three hotkeys, not all 91 members.

Why a copy and not the original:
  - size: a 7 MB / 24 MP photo is slow to draw on; 1600 px is plenty for a box
  - rotation: the phone stores it in EXIF, and annotation tools disagree about honouring it. Baked in, there
    is nothing to disagree about
Boxes come back from Label Studio as PERCENT of the image, so they apply to the full-size photo unchanged
(after the same EXIF rotation, which leaf_data.load_image applies).

    util/make_label_tasks.py                  the mixed photos (2+ members): the ones that need boxes
    util/make_label_tasks.py --which all      every labeled photo
    util/make_label_tasks.py --which single   the single-member photos
    util/make_label_tasks.py -n               dry run: print what would be written
"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
NAME_RE = re.compile(r"^\d{4}_\d{2}_\d{2}_IMG_\d+(?:_(.+))?$")
SET_NAME = "leaf"       # sub-folder of <LS_HOME>/files, and the storage Label Studio serves it from

CONFIG = """<View>
  <Header value="$fname"/>
  <Image name="image" value="$image" zoom="true" zoomControl="true" rotateControl="false"/>
  <RectangleLabels name="box" toName="image" value="$members" strokeWidth="3"/>
</View>
"""


def members_of(path):
    # "2026_10_22_IMG_1624_aspen6_kale_rad1.jpg" -> ["aspen6", "kale", "rad1"]; no tags -> []
    m = NAME_RE.match(path.stem)
    if m is None:
        raise ValueError(f"unexpected file name: {path}")
    return m.group(1).split("_") if m.group(1) else []


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, default=ROOT / "img_processing" / "full", help="labeled photos, one folder per area")
    ap.add_argument("--ls-home", type=Path, default=ROOT / "img_processing" / "label-studio", help="same LS_HOME as labelstudio.sh")
    ap.add_argument("--which", choices=["mixed", "single", "all"], default="mixed")
    ap.add_argument("--max-side", type=int, default=1600, help="longest side of the copies, in pixels")
    ap.add_argument("--quality", type=int, default=88, help="JPEG quality of the copies")
    ap.add_argument("-n", "--dry-run", action="store_true")
    args = ap.parse_args()

    out_dir = args.ls_home / "files" / SET_NAME
    print(f"==> source:  {args.src}")
    print(f"==> copies:  {out_dir}   (longest side {args.max_side} px, JPEG quality {args.quality})")
    print(f"==> which:   {args.which}" + ("   DRY RUN: nothing will be written" if args.dry_run else ""))

    photos = sorted(p for p in args.src.glob("*/*.jpg"))
    tagged = [(p, members_of(p)) for p in photos]

    # Members that never have a photo to themselves can only enter the gallery through a box,
    # so photos containing one are put first in the task list.
    solo = {m[0] for _, m in tagged if len(m) == 1}
    everyone = {x for _, m in tagged for x in m}
    need_box = everyone - solo
    print(f"==> {len(photos)} photos, {len(everyone)} members; {len(need_box)} members have no photo to themselves")

    chosen, skipped = [], Counter()
    for p, m in tagged:
        if not m:
            skipped["unlabeled"] += 1
        elif args.which == "mixed" and len(m) < 2:
            skipped["single-member"] += 1
        elif args.which == "single" and len(m) != 1:
            skipped["mixed"] += 1
        else:
            chosen.append((p, m))
    # photos with the most box-only members first; then fewer members (quicker to do); then by name
    chosen.sort(key=lambda pm: (-len(need_box & set(pm[1])), len(pm[1]), pm[0].name))

    tasks, written, kept, total_bytes = [], 0, 0, 0
    for i, (p, m) in enumerate(chosen, start=1):
        area = p.parent.name
        dest = out_dir / area / p.name
        if dest.exists():
            kept += 1
            print(f"  [{i}/{len(chosen)}] keep   {area}/{p.name}")
        elif args.dry_run:
            print(f"  [{i}/{len(chosen)}] would write {area}/{p.name}")
        else:
            img = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
            img.thumbnail((args.max_side, args.max_side), Image.Resampling.LANCZOS)
            dest.parent.mkdir(parents=True, exist_ok=True)
            img.save(dest, quality=args.quality)
            written += 1
            print(f"  [{i}/{len(chosen)}] write  {area}/{p.name}  {img.width}x{img.height}  {dest.stat().st_size // 1024} kB")
        if dest.exists():
            total_bytes += dest.stat().st_size
        tasks.append({"data": {
            "image": f"/data/local-files/?d={SET_NAME}/{area}/{p.name}",
            "members": [{"value": x} for x in m],
            "fname": p.name,
            "area": area,
            "source": str(p.relative_to(args.src)),      # the full-size photo the boxes belong to
            "box_only_members": sorted(need_box & set(m)),
        }})

    tasks_path = args.ls_home / f"{SET_NAME}_tasks.json"
    config_path = args.ls_home / f"{SET_NAME}_config.xml"
    if not args.dry_run:
        args.ls_home.mkdir(parents=True, exist_ok=True)
        tasks_path.write_text(json.dumps(tasks, indent=1))
        config_path.write_text(CONFIG)

    boxes = sum(len(t["data"]["members"]) for t in tasks)
    print("==> summary")
    print(f"    photos chosen:  {len(chosen)}   (skipped: {dict(skipped)})")
    print(f"    copies written: {written}, already there: {kept}, size on disk: {total_bytes / 1e6:.0f} MB")
    print(f"    boxes to draw:  {boxes}  (one per member per photo)")
    print(f"    first in line:  {sum(1 for t in tasks if t['data']['box_only_members'])} photos containing a member with no photo to itself")
    if args.dry_run:
        print("    DRY RUN: nothing was written")
    else:
        print(f"    tasks:  {tasks_path}")
        print(f"    config: {config_path}")
        print(f"    next:   scripts/labelstudio.sh up && scripts/labelstudio.sh project LEAF {config_path} {tasks_path} {SET_NAME}")


if __name__ == "__main__":
    main()
