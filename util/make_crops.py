#!/usr/bin/env python3
"""Label Studio boxes -> one square crop per box, in data/crops/.

    data/crops/<area>/yyyy_mm_dd_IMG_nnnn-bK_<member>.jpg        K = the box's position in its photo

Each box is cut from the full-size photo, then:
    1. grown by --margin (a fraction of the box, on every side)
    2. straightened, if it was drawn tilted
    3. shrunk so its longest side is at most --size (never enlarged)
    4. centered on a gray square

Single-member photos are left alone: leaf_data reads them whole from data/labeled/.

    util/make_crops.py EXPORT.json             write the crops
    util/make_crops.py EXPORT.json -n          dry run: reads image headers only, writes nothing
    util/make_crops.py EXPORT.json --force     rewrite existing crops (after changing --margin or --size)
    util/make_crops.py EXPORT.json --prune     also delete crops whose box is gone from the export

EXPORT.json is a JSON_MIN export from Label Studio (img_processing/label-studio/exports/).

On helena the exports are in data/boxes/ and the photos in data/labeled/:
    venv/bin/python util/make_crops.py data/boxes/leaf_boxes_2026-12-13_json_min.json --src data/labeled
"""
import argparse
import json
import re
from collections import Counter
from math import ceil, cos, floor, radians, sin
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
NAME_RE = re.compile(r"^(\d{4}_\d{2}_\d{2})_(IMG_\d+)(?:_(.+))?$")
ASPECT_TOL = 0.01               # allowed gap between the annotated copy's and the photo's width / height
GRAY = (128, 128, 128)          # padding, and whatever a tilted box covers outside the photo


def parse(path):
    # "2026_10_22_IMG_1624_aspen6_kale.jpg" -> ("2026_10_22", "IMG_1624", ["aspen6", "kale"])
    m = NAME_RE.match(Path(path).stem)
    if m is None:
        raise ValueError(f"unexpected file name: {path}")
    return m.group(1), m.group(2), (m.group(3).split("_") if m.group(3) else [])


def photo_size(src, b):
    # Full-size (W, H) as displayed, from the header only. The annotated copy tells us the orientation.
    with Image.open(src) as im:
        W, H = im.size
    ow, oh = b["original_width"], b["original_height"]
    if (W > H) != (ow > oh):
        W, H = H, W                                     # stored sideways, turned by its EXIF tag
    if abs(ow / oh - W / H) > ASPECT_TOL:
        raise ValueError(f"{src}: annotated copy is {ow}x{oh} but the photo is {W}x{H}, boxes would not line up")
    return W, H


def box_frame(b, W, H, margin):
    # Percent box -> (x0, y0, w, h, angle) in photo pixels, margin included.
    # (x0, y0) is the top-left corner; angle is clockwise, in degrees, about that corner.
    angle = (b.get("rotation") or 0) % 360
    t = radians(angle)
    w, h = b["width"] / 100 * W, b["height"] / 100 * H
    x0 = b["x"] / 100 * W - margin * (w * cos(t) - h * sin(t))
    y0 = b["y"] / 100 * H - margin * (w * sin(t) + h * cos(t))
    return x0, y0, w * (1 + 2 * margin), h * (1 + 2 * margin), angle


def cut(photo, frame):
    # The frame's pixels, upright
    x0, y0, w, h, angle = frame
    W, H = photo.size
    if not angle:
        return photo.crop((max(0, floor(x0)), max(0, floor(y0)), min(W, ceil(x0 + w)), min(H, ceil(y0 + h))))
    t = radians(angle)
    ux, uy, vx, vy = cos(t), sin(t), -sin(t), cos(t)    # directions of the box's top edge and left edge
    corners = (x0, y0,                                  # top-left
               x0 + h * vx, y0 + h * vy,                # bottom-left
               x0 + w * ux + h * vx, y0 + w * uy + h * vy,      # bottom-right
               x0 + w * ux, y0 + w * uy)                # top-right
    return photo.transform((round(w), round(h)), Image.Transform.QUAD, corners,
                           Image.Resampling.BICUBIC, fillcolor=GRAY)


def square(crop, size):
    # Shrink to fit size x size (never enlarge), then center on a gray square
    crop.thumbnail((size, size), Image.Resampling.LANCZOS)
    side = max(crop.size)
    out = Image.new("RGB", (side, side), GRAY)
    out.paste(crop, ((side - crop.width) // 2, (side - crop.height) // 2))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("export", type=Path, help="JSON_MIN export from Label Studio")
    ap.add_argument("--src", type=Path, default=ROOT / "img_processing" / "full", help="full-size photos, one folder per area")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "crops", help="where the crops go")
    ap.add_argument("--margin", type=float, default=0.1, help="grow each box by this fraction of its size, per side")
    ap.add_argument("--size", type=int, default=512, help="longest side of a saved crop, in pixels")
    ap.add_argument("--min-side", type=int, default=64, help="skip boxes with a side shorter than this in the full-size photo")
    ap.add_argument("--quality", type=int, default=95, help="JPEG quality")
    ap.add_argument("--force", action="store_true", help="rewrite crops that already exist")
    ap.add_argument("--prune", action="store_true", help="delete crops in --out that this export no longer produces")
    ap.add_argument("-n", "--dry-run", action="store_true")
    args = ap.parse_args()
    dry = args.dry_run

    print(f"==> export: {args.export}")
    print(f"==> photos: {args.src}")
    print(f"==> crops:  {args.out}" + ("   DRY RUN: nothing will be written" if dry else ""))
    print(f"==> margin {args.margin}, size {args.size} px, min side {args.min_side} px, "
          f"JPEG quality {args.quality}, force {args.force}, prune {args.prune}")

    tasks = json.loads(args.export.read_text())
    print(f"==> {len(tasks)} tasks in the export")
    n = Counter()
    per_member = Counter()
    wanted = set()                      # every crop this export produces

    for i, task in enumerate(tasks, start=1):
        where = f"[{i}/{len(tasks)}]"
        src = args.src / task["source"]
        boxes = task.get("box") or []
        if not src.exists():
            n["task skipped: photo missing"] += 1
            print(f"  {where} skip  {task['source']}: not in {args.src}")
            continue
        if not boxes:
            n["task without boxes"] += 1
            print(f"  {where} none  {src.name}: no boxes drawn")
            continue
        date, img, members = parse(src)
        unboxed = sorted(set(members) - {b["rectanglelabels"][0] for b in boxes})
        if unboxed:
            n["tagged members left unboxed"] += len(unboxed)
            print(f"  {where} note  {src.name}: no box for {unboxed}")

        W, H = photo_size(src, boxes[0])
        photo = None                    # decoded only if a crop has to be written
        for k, b in enumerate(boxes):
            member = b["rectanglelabels"][0]
            dest = args.out / src.parent.name / f"{date}_{img}-b{k}_{member}.jpg"
            frame = box_frame(b, W, H, args.margin)
            w, h, angle = round(frame[2]), round(frame[3]), frame[4]
            if min(w, h) < args.min_side:
                n["box skipped: too small"] += 1
                print(f"  {where} skip  {dest.name}: {w}x{h} px")
                continue
            wanted.add(dest)
            per_member[member] += 1
            if dest.exists() and not args.force:
                n["crop kept"] += 1
                print(f"  {where} keep  {dest.relative_to(args.out)}")
                continue
            if not dry:
                if photo is None:
                    photo = ImageOps.exif_transpose(Image.open(src)).convert("RGB")
                dest.parent.mkdir(parents=True, exist_ok=True)
                square(cut(photo, frame), args.size).save(dest, quality=args.quality)
            n[("crop to write" if dry else "crop written") + (", straightened" if angle else "")] += 1
            side = min(args.size, max(w, h))
            tilt = f", straightened {angle:.1f} deg" if angle else ""
            print(f"  {where} crop  {dest.relative_to(args.out)}  {w}x{h} -> {side}x{side} px{tilt}")

    # ----- crops on disk that this export no longer produces -----
    stale = sorted(set(args.out.glob("*/*.jpg")) - wanted)
    for p in stale:
        if args.prune and not dry:
            p.unlink()
        print(f"  {'prune' if args.prune else 'stale'}  {p.relative_to(args.out)}")
    if stale:
        n["stale crop deleted" if args.prune else "stale crop left on disk (--prune deletes)"] += len(stale)

    # ----- summary -----
    print("==> summary")
    for key, v in sorted(n.items()):
        print(f"    {key}: {v}")
    counts = sorted(per_member.values())
    if counts:
        print(f"    crops: {sum(counts)} of {len(counts)} members   "
              f"per member: min {counts[0]}, median {counts[len(counts) // 2]}, max {counts[-1]}")
    if dry:
        print("    DRY RUN: nothing was written")
    else:
        print("    next: 01_preprocessing with SETS = (*ld.DEFAULT_SETS, 'crops')")


if __name__ == "__main__":
    main()
