#!/usr/bin/env python3
"""Pack the mixed-photo experiment for one model into data/pi_mixed/<model>/. Run on helena.

The question: on photos with several plants in frame, does boxing and cropping on the device help?
    gallery    single-member photos + hand-box crops from every capture day but the held-out one
    queries    the mixed photos of the held-out day (the day the detector never trained on), whole frames

    model.tflite     the extractor
    gallery.npz      members, prototypes, and every enrolled embedding
    queries.csv      image, the members tagged in it, date
    hand_boxes.json  the hand boxes of every query photo, with their member (the ceiling for any detector)
    images/          the query photos (longest side 1024 px, as the notebooks see them)
    detector.pth     the Faster R-CNN from 09_auto_boxes (weights/frcnn_plant.pth), run with PyTorch on the device
    patches.tflite, patch_head.npz   BioCLIP / Pl@ntNet bundles only: the same extractor with its patch vectors as a
                     second output, and the trained box head (util/patch_boxes.py, then its export step)
    extra_boxes.json desktop-made boxes for the query photos: frcnn and ginjinn (as cached here), and one set
                     per data/cache/boxes/patch-*.json (util/patch_boxes.py); the device uses them as given
    mixed.json       preprocessing, counts, the held-out days

    venv/bin/python util/pi_pack_mixed.py weights/mobilenet_v3_small.tflite

The folder is data/pi_mixed/, not data/pi/, so scripts/pi_bench.sh and scripts/sync.sh leave it alone.
On the Pi:   util/pi_identify_mixed.py data/pi_mixed/mobilenet_v3_small
"""
import argparse
import csv
import json
import shutil
import sys
import time
from math import cos, radians, sin
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "notebooks"))
sys.path.insert(0, str(ROOT / "util"))

import leaf_boxer as lb         # noqa: E402
import leaf_cache as lc         # noqa: E402
import leaf_data as ld          # noqa: E402
import leaf_edge as le          # noqa: E402
import leaf_litert as ll        # noqa: E402
import leaf_patches as lpt      # noqa: E402
import leaf_pipeline as lp      # noqa: E402
from pi_pack import preprocess_for      # noqa: E402

SETS = ("labeled", "crops")


def labeled_hand_boxes(export=lb.EXPORT):
    # {image key: [[member, x1, y1, x2, y2], ...]}: leaf_boxer.load_hand_boxes with the member kept
    out = {}
    for task in json.loads(Path(export).read_text()):
        boxes = []
        for b in task.get("box") or []:
            if not b.get("rectanglelabels"):
                continue
            W, H = b["original_width"], b["original_height"]
            x, y, w, h = b["x"] / 100 * W, b["y"] / 100 * H, b["width"] / 100 * W, b["height"] / 100 * H
            t = radians(b.get("rotation") or 0)
            xs = [x, x + w * cos(t), x + w * cos(t) - h * sin(t), x - h * sin(t)]
            ys = [y, y + w * sin(t), y + w * sin(t) + h * cos(t), y + h * cos(t)]
            box = [max(0, min(xs)) / W, max(0, min(ys)) / H, min(W, max(xs)) / W, min(H, max(ys)) / H]
            if min(box[2] - box[0], box[3] - box[1]) >= lb.MIN_SIDE:
                boxes.append([b["rectanglelabels"][0], *box])
        if boxes:
            out[f"{ld.FULL_SET}/{task['source']}"] = boxes
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("model", type=Path, help="the extractor .tflite to pack")
    parser.add_argument("--name", help="bundle and embedding-cache name (default: the model's file name)")
    parser.add_argument("--max-queries", type=int, help="pack only the first this many query photos")
    args = parser.parse_args()

    name = args.name or args.model.stem
    prep = preprocess_for(name)
    out = lc.DATA_DIR / "pi_mixed" / name
    print(f"[1/6] model {args.model.name} ({args.model.stat().st_size / 1e6:.1f} MB), preprocessing {prep}")
    print(f"      bundle -> data/pi_mixed/{name}")
    if not lb.WEIGHTS.exists():
        raise SystemExit(f"missing weights/{lb.WEIGHTS.name}: 09_auto_boxes trains it")

    print("[2/6] hand boxes and the held-out day (same split as the detectors)")
    boxes = labeled_hand_boxes()
    _, val_keys = lb.split_by_day(sorted(boxes))
    held_days = sorted({Path(k).name[:10] for k in val_keys})
    if args.max_queries:
        val_keys = val_keys[:args.max_queries]

    cat = ld.catalogue(sets=SETS)
    cat_day = cat.date.map(lambda day: day.strftime("%Y_%m_%d"))
    is_enrolled = (~cat_day.isin(held_days)).to_numpy()
    print(f"[3/6] catalogue {'+'.join(SETS)}: {len(cat)} images, {cat.cls.nunique()} members; "
          f"{is_enrolled.sum()} enrolled (every day but {', '.join(held_days)}), {(~is_enrolled).sum()} left out")

    print(f"[4/6] embeddings from the .tflite (cache name {name!r})")
    extractor = lp.Lazy(lambda: ll.LiteRTExtractor(args.model, **prep))
    embs = lp.embed_keys(cat.path, name, extractor)
    classes, protos = lp.prototypes(embs[is_enrolled], cat.cls[is_enrolled])
    gallery = le.Gallery(classes, protos, embs[is_enrolled], cat.cls[is_enrolled])
    enrolled = set(gallery.classes)
    print(f"      gallery: {len(gallery.classes)} members, {is_enrolled.sum()} embeddings of length {embs.shape[1]}")

    print(f"[5/6] writing data/pi_mixed/{name}")
    (out / "images").mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.model, out / "model.tflite")
    gallery.save(out / "gallery.npz")
    shutil.copy2(lb.WEIGHTS, out / "detector.pth")
    copied = skipped = tags = tags_enrolled = n_boxes = no_enrolled = 0
    hand = {}
    with open(out / "queries.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "members", "date"])
        for key in val_keys:
            members = ld.parse_members(ld.parse_name(key)[1])
            tags += len(members)
            tags_enrolled += sum(m in enrolled for m in members)
            no_enrolled += not any(m in enrolled for m in members)
            ld.load_variant(key)                                # makes the 1024 px copy if it is not on disk yet
            source = ld.variant_path(key)
            image = str(Path("images") / Path(key).with_suffix(".jpg"))
            target = out / image
            if target.exists() and target.stat().st_size == source.stat().st_size:
                skipped += 1
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
                copied += 1
            writer.writerow([image, "|".join(members), Path(key).name[:10]])
            hand[image] = boxes[key]
            n_boxes += len(boxes[key])
    wanted = {out / image for image in hand}
    stale = [p for p in (out / "images").rglob("*.jpg") if p not in wanted]
    for path in stale:
        path.unlink()
    (out / "hand_boxes.json").write_text(json.dumps(hand))
    patch_model = next((key for key in ("bioclip", "plantnet") if name.startswith(key)), None)
    packed_patches = []
    for source, target in ([(lpt.patches_file(patch_model), "patches.tflite"), (lpt.head_file(patch_model), "patch_head.npz")]
                           if patch_model else []):
        if source.exists():
            shutil.copy2(source, out / target)
            packed_patches.append(target)
        else:
            print(f"      weights/{source.name} not found: {target} left out (util/patch_boxes.py, then its export step)")
    print(f"      on-device patch boxer: {', '.join(packed_patches) or 'none (not a BioCLIP / Pl@ntNet bundle, or files missing)'}")
    image_of = {key: str(Path("images") / Path(key).with_suffix(".jpg")) for key in val_keys}
    extra = {}
    sets = {"frcnn": lb.frcnn_predictions(val_keys)}
    ginjinn_file = lb.find_ginjinn_predictions()
    if ginjinn_file:
        sets["ginjinn"] = lb.ginjinn_predictions(ginjinn_file, val_keys)
    else:
        print("      no GinJinn2 prediction file found: its boxes are left out")
    for set_name, saved in sets.items():
        extra[set_name] = {image_of[key]: saved[key] for key in val_keys}
        print(f"      extra boxes {set_name}: {sum(len(saved[key]) for key in val_keys)} boxes on {len(val_keys)} query photos")
    for path in sorted((lc.CACHE_DIR / "boxes").glob("patch-*.json")):
        saved = json.loads(path.read_text())
        have = [key for key in val_keys if key in saved]
        extra[path.stem] = {image_of[key]: saved[key] for key in have}
        print(f"      extra boxes {path.stem}: {len(have)} of {len(val_keys)} query photos, "
              f"{sum(len(saved[key]) for key in have)} boxes")
    if not any(name.startswith("patch-") for name in extra):
        print("      no data/cache/boxes/patch-*.json: run util/patch_boxes.py to add the patch boxers")
    (out / "extra_boxes.json").write_text(json.dumps(extra))

    print("[6/6] mixed.json")
    (out / "mixed.json").write_text(json.dumps({
        "name": name, "model": args.model.name, "model_mb": args.model.stat().st_size / 1e6, "preprocess": prep,
        "catalogue": "+".join(SETS), "variant": ld.variant_tag(), "held_out_days": held_days,
        "members": len(gallery.classes), "enrolled_images": int(is_enrolled.sum()), "embedding_length": int(embs.shape[1]),
        "queries": len(val_keys), "member_tags": tags, "member_tags_enrolled": tags_enrolled, "hand_boxes": n_boxes,
        "detector": lb.WEIGHTS.name, "detector_mb": lb.WEIGHTS.stat().st_size / 1e6, "extra_boxes": sorted(extra), "patch_model": patch_model, "patch_files": packed_patches,
        "packed": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }, indent=2))

    size_mb = sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) / 1e6
    print(f"\nSummary: {name}")
    print(f"  gallery: {len(gallery.classes)} members from {is_enrolled.sum()} images; held-out days {', '.join(held_days)}")
    print(f"  queries: {len(val_keys)} mixed photos, {tags} member tags ({tags_enrolled} of them enrolled), "
          f"{n_boxes} hand boxes; {no_enrolled} photos with no enrolled member")
    print(f"  images copied {copied}, already there {skipped}, stale removed {len(stale)}")
    print(f"  detector {lb.WEIGHTS.name} ({lb.WEIGHTS.stat().st_size / 1e6:.1f} MB); extra box sets: {', '.join(sorted(extra))}; "
          f"bundle total {size_mb:.0f} MB")
    print(f"  next: copy data/pi_mixed/ to the Pi, then util/pi_identify_mixed.py data/pi_mixed/{name}")


if __name__ == "__main__":
    main()
