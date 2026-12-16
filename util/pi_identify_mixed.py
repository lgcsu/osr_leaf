#!/usr/bin/env python3
"""Mixed photos on the device: does cropping before the extractor help? Reads a bundle made by util/pi_pack_mixed.py.

Each photo (several plants in frame) is identified four ways, with the same extractor and gallery:
    whole    the frame as it is (what the device does today)
    pad      the frame centered on a gray square (nothing cut, nothing squashed)
    detect   the Faster R-CNN from 09_auto_boxes, run here with PyTorch; each box cut out like a hand crop,
             no box = the whole frame. Skipped when torch / torchvision are not installed.
    hand     the hand-drawn boxes: the most any detector could give
    cluster  BioCLIP / Pl@ntNet bundles: one extra pass of the extractor gives its 14 x 14 patch vectors; similar
             patches are grouped and boxed (no training). Runs here, on the device.
    head     the same patch vectors through the small trained box head. Runs here, on the device.
    tiles    no boxer: the whole frame plus an overlapping grid of tiles (--tiles 2 = 2 x 2)
    frcnn, ginjinn, patch-*   boxes made on the desktop (extra_boxes.json in the bundle): the two trained
             detectors, and boxes from the extractors' own patch features.
             Only the crops are timed here: the box step itself did not run on the device.
A way with several crops scores every member by its best crop.

    util/pi_identify_mixed.py data/pi_mixed/mobilenet_v3_small
    util/pi_identify_mixed.py data/pi_mixed/mobilenet_v3_small --limit 10 --ways whole detect
    util/pi_identify_mixed.py data/pi_mixed/bioclip-dyn --score 0.3 --max-boxes 6

Needs numpy, pillow and ai-edge-litert (torch and torchvision only for detect). Each run writes results/pi_mixed/<bundle>__<time>/ :
photos.csv (one row per photo and way) and summary.json.

Accuracy, per photo with n enrolled members in frame (then averaged over photos):
    in top n     share of those members among the n best answers (a frame showing n members gets n guesses)
    in top 5     share of them among the five best (out of min(n, 5))
    top 1 right  the best answer is one of them
"""
import argparse
import csv
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "notebooks"))
sys.path.insert(0, str(ROOT / "util"))

import leaf_detect as ldt       # noqa: E402
import leaf_edge as le          # noqa: E402
import leaf_litert as ll        # noqa: E402
import leaf_patches as lpt      # noqa: E402
from pi_identify import clock_time, cpu_temp, latency, peak_memory_mb, read_text, throttled, version_of     # noqa: E402

WAYS = ("whole", "pad", "detect", "hand", "tiles")
BOXED = ("detect", "cluster", "head")            # ways whose boxes are made here, on the device
STAGES = ("load", "detect", "prep", "model", "score")
WARMUP_RUNS = 3


def embed(crop, extractor, ms):
    t0 = time.perf_counter()
    x = extractor.preprocess(crop)
    t1 = time.perf_counter()
    vector = ll.invoke(extractor.interp, x)[extractor.output].reshape(-1)
    emb = vector / (np.linalg.norm(vector) + 1e-9)
    ms["prep"] += (t1 - t0) * 1000
    ms["model"] += (time.perf_counter() - t1) * 1000
    return emb


def identify(crops, extractor, gallery, scoring, ms):
    # -> (every member's best score over the crops, each crop's best member)
    merged, picks = None, []
    for crop in crops:
        emb = embed(crop, extractor, ms)
        t0 = time.perf_counter()
        scores = gallery.scores(emb, scoring)
        picks.append(gallery.classes[int(np.argmax(scores))])
        merged = scores if merged is None else np.maximum(merged, scores)
        ms["score"] += (time.perf_counter() - t0) * 1000
    return merged, picks


def grade(merged, gallery, truth):
    # truth: the enrolled members in frame
    order = [gallery.classes[j] for j in np.argsort(-merged)]
    n = len(truth)
    return {"in_top_n": len(truth & set(order[:n])) / n,
            "in_top_5": len(truth & set(order[:5])) / min(n, 5),
            "top1_right": float(order[0] in truth),
            "top5": order[:5]}


def tile_boxes(grid, overlap=0.2):
    # grid x grid tiles, each a bit wider than 1 / grid so neighbors overlap. grid 2 -> tiles of 0.6, starting at 0 and 0.4
    side = min(1.0, (1 + overlap) / grid)
    starts = [i * (1 - side) / max(1, grid - 1) for i in range(grid)]
    return [[x, y, x + side, y + side] for y in starts for x in starts]


def cut(img, box):
    W, H = img.size
    return img.crop((round(box[0] * W), round(box[1] * H), round(box[2] * W), round(box[3] * H)))


def mean(values):
    return float(np.mean(values)) if len(values) else None


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("bundle", type=Path, help="a folder made by util/pi_pack_mixed.py")
    parser.add_argument("--ways", nargs="+", help="default: all five, plus every box set in extra_boxes.json")
    parser.add_argument("--tiles", type=int, default=2, help="tiles per side for the tiles way (default 2)")
    parser.add_argument("--scoring", choices=le.SCORINGS, default="proto+nn")
    parser.add_argument("--score", type=float, default=0.5, help="keep detector boxes at or above this score (default 0.5)")
    parser.add_argument("--max-boxes", type=int, default=4, help="most detector boxes used per photo (default 4)")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--limit", type=int, help="stop after this many photos")
    parser.add_argument("-q", "--quiet", action="store_true", help="a progress line every 10 photos instead of one per photo")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "pi_mixed")
    args = parser.parse_args()

    bundle = json.loads((args.bundle / "mixed.json").read_text())
    extra_path = args.bundle / "extra_boxes.json"
    extra_boxes = json.loads(extra_path.read_text()) if extra_path.exists() else {}
    on_device = [way for way, needed in (("cluster", ["patches.tflite"]), ("head", ["patches.tflite", "patch_head.npz"]))
                 if all((args.bundle / name).exists() for name in needed)]
    known = list(WAYS) + on_device + sorted(extra_boxes)
    args.ways = args.ways or known
    unknown = [way for way in args.ways if way not in known]
    if unknown:
        raise SystemExit(f"unknown way(s) {unknown}: this bundle has {known}")
    device = read_text("/proc/device-tree/model") or platform.node()
    temp_start = cpu_temp()
    print(f"[1/4] bundle {bundle['name']}: {bundle['model']} ({bundle['model_mb']:.1f} MB), detector "
          f"{bundle['detector']} ({bundle['detector_mb']:.1f} MB), held-out days {', '.join(bundle['held_out_days'])}")
    print(f"      device: {device} ({platform.machine()}), python {platform.python_version()}, threads {args.threads}, "
          f"cpu {temp_start} C")

    gallery = le.Gallery.load(args.bundle / "gallery.npz")
    enrolled = set(gallery.classes)
    prep = bundle["preprocess"]
    t0 = time.perf_counter()
    extractor = ll.LiteRTExtractor(args.bundle / "model.tflite", scale=prep["scale"], mean=prep["mean"],
                                   std=prep["std"], num_threads=args.threads)
    extractor_load_ms = (time.perf_counter() - t0) * 1000
    blank = np.zeros(extractor.inp["shape"], dtype=extractor.inp["dtype"])
    for _ in range(WARMUP_RUNS):
        ll.invoke(extractor.interp, blank)
    memory_extractor_mb = peak_memory_mb()
    detector, detector_load_ms = None, None
    if "detect" in args.ways:
        t0 = time.perf_counter()
        try:
            detector = ldt.TorchFrcnn(args.bundle / "detector.pth", args.threads)
        except ImportError as error:
            print(f"      detect way dropped: {error} (install torch and torchvision to run the detector here)")
            args.ways = [way for way in args.ways if way != "detect"]
        else:
            detector_load_ms = (time.perf_counter() - t0) * 1000
            detector(Image.new("RGB", (1024, 768), ldt.GRAY))          # one warm-up photo
    patcher, patch_head = None, None
    if {"cluster", "head"} & set(args.ways):
        patcher = ll.LiteRTExtractor(args.bundle / "patches.tflite", scale=prep["scale"], mean=prep["mean"],
                                     std=prep["std"], num_threads=args.threads)
        for _ in range(WARMUP_RUNS):
            ll.invoke(patcher.interp, np.zeros(patcher.inp["shape"], dtype=patcher.inp["dtype"]))
        if "head" in args.ways:
            patch_head = dict(np.load(args.bundle / "patch_head.npz"))
        print(f"      patch model {patcher.size_mb:.1f} MB loaded for the cluster / head ways"
              + (f", box head {sum(v.size for v in patch_head.values()) / 1e3:.0f} k weights" if patch_head else ""))
    memory_loaded_mb = peak_memory_mb()
    print(f"[2/4] gallery: {len(gallery.classes)} members, {len(gallery.embs)} embeddings of length {gallery.embs.shape[1]}")
    print(f"      extractor loaded in {extractor_load_ms:.0f} ms, input {extractor.size}, memory {memory_extractor_mb:.0f} MB")
    if detector:
        print(f"      detector loaded in {detector_load_ms:.0f} ms (PyTorch, CPU, {args.threads} threads), "
              f"memory with both {memory_loaded_mb:.0f} MB; boxes kept: score >= {args.score}, at most {args.max_boxes}")

    with open(args.bundle / "queries.csv", newline="") as f:
        photos = list(csv.DictReader(f))
    hand_boxes = json.loads((args.bundle / "hand_boxes.json").read_text())
    total = len(photos)
    photos = photos[:args.limit] if args.limit else photos
    print(f"[3/4] {len(photos)} of {total} photos x {len(args.ways)} ways ({', '.join(args.ways)}), {args.scoring} scoring")

    rows, skipped, missing = [], 0, 0
    found = {way: {"hand_boxes": 0, "predicted": 0, "matched": 0} for way in args.ways if way in BOXED or way in extra_boxes}
    started_at = clock_time()
    print(f"      photos started  {started_at}", flush=True)
    started = time.perf_counter()
    for number, photo in enumerate(photos, start=1):
        path = args.bundle / photo["image"]
        tagged = photo["members"].split("|")
        truth = {m for m in tagged if m in enrolled}
        if not path.exists():
            print(f"  [{number}/{len(photos)}] {photo['image']}: file not found, skipped")
            missing += 1
            continue
        if not truth:
            print(f"  [{number}/{len(photos)}] {path.name}: none of its members is enrolled, skipped")
            skipped += 1
            continue
        t0 = time.perf_counter()
        image = Image.open(path).convert("RGB")
        load_ms = (time.perf_counter() - t0) * 1000
        hand = hand_boxes.get(photo["image"], [])
        line = []
        for way in args.ways:
            ms = dict.fromkeys(STAGES, 0.0)
            ms["load"] = load_ms
            labels, box_note = [], ""
            if way == "whole":
                crops = [image]
            elif way == "pad":
                t0 = time.perf_counter()
                crops = [ldt.pad_square(image)]
                ms["prep"] += (time.perf_counter() - t0) * 1000
            elif way == "detect":
                t0 = time.perf_counter()
                preds = detector(image, args.score, args.max_boxes)
                ms["detect"] = (time.perf_counter() - t0) * 1000
                t0 = time.perf_counter()
                crops = [ldt.crop_box(image, p[1:]) for p in preds] or [image]
                ms["prep"] += (time.perf_counter() - t0) * 1000
                matched = ldt.match(preds, [b[1:] for b in hand])
                box_note = f" ({len(preds)} boxes, {matched} on a hand box)"
            elif way in ("cluster", "head"):
                t0 = time.perf_counter()
                _, tokens = lpt.split_outputs(ll.invoke(patcher.interp, patcher.preprocess(image)))
                preds = (lpt.cluster_boxes(tokens) if way == "cluster" else
                         lpt.numpy_head_boxes(patch_head, tokens, args.score))[:args.max_boxes]
                ms["detect"] = (time.perf_counter() - t0) * 1000
                t0 = time.perf_counter()
                crops = [ldt.crop_box(image, p[1:]) for p in preds] or [image]
                ms["prep"] += (time.perf_counter() - t0) * 1000
                matched = ldt.match(preds, [b[1:] for b in hand])
                box_note = f" ({len(preds)} boxes, {matched} on a hand box)"
            elif way == "tiles":
                t0 = time.perf_counter()
                crops = [image] + [cut(image, box) for box in tile_boxes(args.tiles)]
                ms["prep"] += (time.perf_counter() - t0) * 1000
            elif way in extra_boxes:
                preds = [p for p in extra_boxes[way].get(photo["image"], []) if p[0] >= args.score][:args.max_boxes]
                t0 = time.perf_counter()
                crops = [ldt.crop_box(image, p[1:]) for p in preds] or [image]
                ms["prep"] += (time.perf_counter() - t0) * 1000
                matched = ldt.match(preds, [b[1:] for b in hand])
                box_note = f" ({len(preds)} boxes, {matched} on a hand box)"
            else:
                t0 = time.perf_counter()
                crops = [ldt.crop_box(image, b[1:]) for b in hand] or [image]
                labels = [b[0] for b in hand]
                ms["prep"] += (time.perf_counter() - t0) * 1000
            if way in found:
                found[way]["hand_boxes"] += len(hand)
                found[way]["predicted"] += len(preds)
                found[way]["matched"] += matched
            merged, picks = identify(crops, extractor, gallery, args.scoring, ms)
            result = grade(merged, gallery, truth)
            row = {"image": photo["image"], "way": way, "members_in_frame": len(tagged), "enrolled_in_frame": len(truth),
                   "crops": len(crops), "in_top_n": round(result["in_top_n"], 4), "in_top_5": round(result["in_top_5"], 4),
                   "top1_right": int(result["top1_right"]), "crop_picks_in_frame": sum(p in truth for p in picks),
                   # hand boxes only: the crop's best answer is the member the box was drawn for
                   "crop_picks_own_member": sum(p == label for p, label in zip(picks, labels)) if labels else "",
                   "crops_with_enrolled_member": sum(label in enrolled for label in labels) if labels else "",
                   "top5": " ".join(result["top5"])}
            row.update({f"{stage}_ms": round(ms[stage], 2) for stage in STAGES})
            row["total_ms"] = round(sum(ms.values()), 2)
            rows.append(row)
            line.append(f"{way} {result['in_top_n']:.2f} {row['total_ms']:.0f} ms{box_note}")
        if not args.quiet:
            print(f"  [{number}/{len(photos)}] {path.name}  n={len(truth)}   " + "   ".join(line), flush=True)
        elif number % 10 == 0 or number == len(photos):
            print(f"  {number}/{len(photos)} photos done", flush=True)
    wall_s = time.perf_counter() - started
    print(f"      photos finished {clock_time()}  ({wall_s:.1f} s)", flush=True)
    if not rows:
        raise SystemExit("no photo was identified: nothing to summarize")

    table = {}
    for way in args.ways:
        mine = [row for row in rows if row["way"] == way]
        own = [row for row in mine if row["crop_picks_own_member"] != ""]
        table[way] = {
            "photos": len(mine), "crops_per_photo": mean([row["crops"] for row in mine]),
            "in_top_n": mean([row["in_top_n"] for row in mine]), "in_top_5": mean([row["in_top_5"] for row in mine]),
            "top1_right": mean([row["top1_right"] for row in mine]),
            "crop_picks_in_frame": sum(row["crop_picks_in_frame"] for row in mine) / sum(row["crops"] for row in mine),
            "crop_rank1_own_member": (sum(row["crop_picks_own_member"] for row in own)
                                      / max(1, sum(row["crops_with_enrolled_member"] for row in own))) if own else None,
            "latency_ms": {stage: latency([row[f"{stage}_ms"] for row in mine]) for stage in STAGES + ("total",)},
        }
    box_grades = {}
    for way, counts in found.items():
        if counts["hand_boxes"]:
            box_grades[way] = {**counts, "score": args.score, "max_boxes": args.max_boxes,
                               "boxes_made_on": "device" if way in BOXED else "desktop",
                               "recall": counts["matched"] / counts["hand_boxes"],
                               "precision": counts["matched"] / counts["predicted"] if counts["predicted"] else None}
    summary = {
        "bundle": bundle["name"], "model": bundle["model"], "model_mb": bundle["model_mb"],
        "detector": bundle["detector"], "detector_mb": bundle["detector_mb"], "scoring": args.scoring,
        "ways": table, "box_grades": box_grades, "tiles_per_side": args.tiles,
        "photos": len(rows) // len(args.ways), "photos_without_enrolled_member": skipped, "missing_files": missing,
        "members": len(gallery.classes), "enrolled_images": int(len(gallery.embs)), "held_out_days": bundle["held_out_days"],
        "device": device, "host": platform.node(), "machine": platform.machine(), "threads": args.threads,
        "python": platform.python_version(),
        "versions": {package: version_of(package) for package in ("ai-edge-litert", "numpy", "pillow")},
        "extractor_load_ms": extractor_load_ms, "detector_load_ms": detector_load_ms,
        "memory_extractor_mb": memory_extractor_mb, "memory_loaded_mb": memory_loaded_mb, "peak_memory_mb": peak_memory_mb(),
        "cpu_temp_start_c": temp_start, "cpu_temp_end_c": cpu_temp(), "throttled_end": throttled(),
        "xnnpack_refused": sorted(Path(p).name for p in ll.XNNPACK_REFUSED),
        "timer": "time.perf_counter", "warmup_runs": WARMUP_RUNS, "wall_seconds": wall_s,
        "photos_started": started_at, "finished": time.strftime("%Y-%m-%dT%H:%M:%S"), "command": " ".join(sys.argv[1:]),
    }

    out = args.out / f"{bundle['name']}__{time.strftime('%Y%m%d-%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "photos.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[4/4] wrote {out / 'photos.csv'} ({len(rows)} rows) and {out / 'summary.json'}")

    print(f"\nSummary: {bundle['name']}, {args.scoring} scoring, on {device}")
    print(f"  photos {summary['photos']} (skipped: {skipped} with no enrolled member, {missing} missing files); "
          f"gallery {len(gallery.classes)} members")
    print("  way                     crops  in top n  in top 5  top 1 right  crop pick in frame   mean ms   p95 ms   detect ms  model ms")
    for way in args.ways:
        t = table[way]
        print(f"  {way:22s} {t['crops_per_photo']:6.2f} {t['in_top_n']:9.3f} {t['in_top_5']:9.3f} {t['top1_right']:12.3f} "
              f"{t['crop_picks_in_frame']:19.3f} {t['latency_ms']['total']['mean']:9.1f} {t['latency_ms']['total']['p95']:8.1f} "
              f"{t['latency_ms']['detect']['mean']:11.1f} {t['latency_ms']['model']['mean']:9.1f}")
    if "hand" in table and table["hand"]["crop_rank1_own_member"] is not None:
        print(f"  hand crops naming their own member first: {table['hand']['crop_rank1_own_member']:.3f}")
    for way, g in box_grades.items():
        precision = "n/a" if g["precision"] is None else f"{g['precision']:.2f}"
        print(f"  boxes, {way} (made on the {g['boxes_made_on']}; score >= {args.score}, at most {args.max_boxes}): "
              f"{g['predicted']} for {g['hand_boxes']} hand boxes, {g['matched']} matched "
              f"(recall {g['recall']:.2f}, precision {precision})")
    if any(g["boxes_made_on"] == "desktop" for g in box_grades.values()):
        print("  note: for boxes made on the desktop the times cover the crops only, not the box step")
    print(f"  memory: {memory_extractor_mb:.0f} MB with the extractor, {memory_loaded_mb:.0f} MB with the detector too, "
          f"{summary['peak_memory_mb']:.0f} MB peak")
    print(f"  cpu temperature: {temp_start} C at the start, {summary['cpu_temp_end_c']} C at the end")


if __name__ == "__main__":
    main()
