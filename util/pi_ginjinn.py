#!/usr/bin/env python3
"""GinJinn2's detector on the device, with LiteRT: time it and grade its boxes on a mixed bundle's photos.

    util/pi_ginjinn.py data/pi_mixed/bioclip-dyn                 every query photo
    util/pi_ginjinn.py data/pi_mixed/bioclip-dyn --limit 10      the first 10
    util/pi_ginjinn.py data/pi_mixed/bioclip-dyn --proposals 300 fewer proposals: faster, may lose boxes

The bundle needs ginjinn_backbone.tflite, ginjinn_head.tflite and ginjinn.json (util/ginjinn_convert.py --into).
Boxes are graded against the hand boxes, and compared with the boxes GinJinn2 made on the desktop
(extra_boxes.json, set "ginjinn"). Writes results/pi_mixed/ginjinn-litert__<bundle>__<time>/ :
per_photo.csv, boxes.json (same layout as extra_boxes.json), summary.json.
Needs numpy, pillow and ai-edge-litert. Written 2026-12-15, not run yet.
"""
import argparse
import csv
import json
import platform
import sys
import time
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "notebooks"))
sys.path.insert(0, str(ROOT / "util"))

import leaf_detect as ldt       # noqa: E402
import leaf_rcnn as lr          # noqa: E402
from pi_identify import clock_time, cpu_temp, latency, peak_memory_mb, read_text, throttled     # noqa: E402

FILES = ("ginjinn_backbone.tflite", "ginjinn_head.tflite", "ginjinn.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("bundle", type=Path, help="a folder made by util/pi_pack_mixed.py, with the three ginjinn files")
    parser.add_argument("--score", type=float, default=0.5, help="keep boxes at or above this score (default 0.5)")
    parser.add_argument("--max-boxes", type=int, default=20, help="most boxes kept per photo (default 20)")
    parser.add_argument("--proposals", type=int, help="proposals passed to the head (default: the converter's, 1000)")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--limit", type=int, help="stop after this many photos")
    parser.add_argument("-q", "--quiet", action="store_true", help="a progress line every 10 photos instead of one per photo")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "pi_mixed")
    args = parser.parse_args()

    backbone_path, head_path, cfg_path = (args.bundle / name for name in FILES)
    absent = [p.name for p in (backbone_path, head_path, cfg_path) if not p.exists()]
    if absent:
        raise SystemExit(f"{args.bundle} has no {', '.join(absent)}: util/ginjinn_convert.py --into <bundle> on the desktop, then sync")
    bundle = json.loads((args.bundle / "mixed.json").read_text())
    cfg = json.loads(cfg_path.read_text())
    device = read_text("/proc/device-tree/model") or platform.node()
    temp_start = cpu_temp()
    size_mb = sum(p.stat().st_size for p in (backbone_path, head_path)) / 1e6
    print(f"[1/4] bundle {bundle['name']}; detector GinJinn2 (LiteRT), {size_mb:.0f} MB in two files, input {cfg['side']} x {cfg['side']}")
    print(f"      device: {device} ({platform.machine()}), python {platform.python_version()}, threads {args.threads}, cpu {temp_start} C")

    memory_before_mb = peak_memory_mb()
    t0 = time.perf_counter()
    detector = lr.LiteRTGinjinn(backbone_path, head_path, cfg, args.threads)
    load_ms = (time.perf_counter() - t0) * 1000
    _, warm_ms, _ = detector(Image.new("RGB", (1024, 768), ldt.GRAY), args.score, args.max_boxes, args.proposals)
    memory_loaded_mb = peak_memory_mb()
    print(f"[2/4] loaded in {load_ms:.0f} ms; one warm-up photo {sum(warm_ms.values()):.0f} ms; "
          f"memory {memory_before_mb:.0f} -> {memory_loaded_mb:.0f} MB; boxes kept: score >= {args.score}, at most {args.max_boxes}; "
          f"proposals {args.proposals or cfg['post_nms']}")

    with open(args.bundle / "queries.csv", newline="") as f:
        photos = list(csv.DictReader(f))
    hand_boxes = json.loads((args.bundle / "hand_boxes.json").read_text())
    extra_path = args.bundle / "extra_boxes.json"
    desktop = json.loads(extra_path.read_text()).get("ginjinn", {}) if extra_path.exists() else {}
    total = len(photos)
    photos = photos[:args.limit] if args.limit else photos
    print(f"[3/4] {len(photos)} of {total} photos; desktop GinJinn2 boxes for {sum(p['image'] in desktop for p in photos)} of them")

    rows, boxes_out, missing = [], {}, 0
    counts = {"hand_boxes": 0, "predicted": 0, "matched": 0, "desktop_boxes": 0, "desktop_found": 0}
    started_at = clock_time()
    print(f"      photos started  {started_at}", flush=True)
    started = time.perf_counter()
    for number, photo in enumerate(photos, start=1):
        path = args.bundle / photo["image"]
        if not path.exists():
            print(f"  [{number}/{len(photos)}] {photo['image']}: file not found, skipped")
            missing += 1
            continue
        t0 = time.perf_counter()
        image = Image.open(path).convert("RGB")
        load_photo_ms = (time.perf_counter() - t0) * 1000
        preds, ms, n_proposals = detector(image, args.score, args.max_boxes, args.proposals)
        truth = [box[1:] for box in hand_boxes.get(photo["image"], [])]
        matched = ldt.match(preds, truth)
        theirs = [p for p in desktop.get(photo["image"], []) if p[0] >= args.score][:args.max_boxes]
        same = sum(max((ldt.iou(t[1:], p[1:]) for p in preds), default=0.0) >= 0.5 for t in theirs)
        for key, value in (("hand_boxes", len(truth)), ("predicted", len(preds)), ("matched", matched),
                           ("desktop_boxes", len(theirs)), ("desktop_found", same)):
            counts[key] += value
        detect_ms = sum(ms.values())
        row = {"image": photo["image"], "hand_boxes": len(truth), "predicted": len(preds), "matched": matched,
               "desktop_boxes": len(theirs), "desktop_found": same, "proposals": n_proposals, "load_ms": round(load_photo_ms, 2),
               **{f"{step}_ms": round(ms[step], 2) for step in detector.STEPS}, "detect_ms": round(detect_ms, 2)}
        rows.append(row)
        boxes_out[photo["image"]] = [[round(v, 4) for v in p] for p in preds]
        if not args.quiet:
            print(f"  [{number}/{len(photos)}] {path.name}  boxes {len(preds)} (hand {len(truth)}, matched {matched}; "
                  f"desktop {len(theirs)}, same {same})  backbone {ms['backbone']:.0f}  head {ms['head']:.0f}  "
                  f"= {detect_ms:.0f} ms", flush=True)
        elif number % 10 == 0 or number == len(photos):
            print(f"  {number}/{len(photos)} photos done", flush=True)
    wall_s = time.perf_counter() - started
    print(f"      photos finished {clock_time()}  ({wall_s:.1f} s)", flush=True)
    if not rows:
        raise SystemExit("no photo was boxed: nothing to summarize")

    steps = {step: latency([row[f"{step}_ms"] for row in rows]) for step in detector.STEPS}
    steps["total"] = latency([row["detect_ms"] for row in rows])
    summary = {
        "bundle": bundle["name"], "detector": "ginjinn2 (LiteRT, split)", "detector_mb": size_mb, "config": cfg,
        "device": device, "machine": platform.machine(), "threads": args.threads, "score": args.score,
        "max_boxes": args.max_boxes, "proposals": args.proposals or cfg["post_nms"],
        "photos": len(rows), "missing_files": missing, **counts,
        "recall": counts["matched"] / counts["hand_boxes"] if counts["hand_boxes"] else None,
        "precision": counts["matched"] / counts["predicted"] if counts["predicted"] else None,
        "desktop_boxes_found": counts["desktop_found"] / counts["desktop_boxes"] if counts["desktop_boxes"] else None,
        "latency_ms": steps, "load_ms": load_ms, "memory_before_mb": memory_before_mb, "memory_loaded_mb": memory_loaded_mb,
        "peak_memory_mb": peak_memory_mb(), "cpu_temp_start_c": temp_start, "cpu_temp_end_c": cpu_temp(),
        "throttled_end": throttled(), "started": started_at, "wall_seconds": wall_s,
    }
    out = args.out / f"ginjinn-litert__{bundle['name']}__{time.strftime('%Y%m%d-%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "per_photo.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out / "boxes.json").write_text(json.dumps({"ginjinn-litert": boxes_out}))
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    fmt = lambda value: "--" if value is None else f"{value:.2f}"      # noqa: E731
    print(f"[4/4] summary: {len(rows)} photos, {missing} missing")
    print(f"  boxes: {counts['predicted']} predicted for {counts['hand_boxes']} hand boxes; "
          f"recall {fmt(summary['recall'])}, precision {fmt(summary['precision'])} (IoU 0.5, score >= {args.score})")
    print(f"  against the desktop GinJinn2 boxes: {counts['desktop_found']} of {counts['desktop_boxes']} found "
          f"({fmt(summary['desktop_boxes_found'])})")
    print("  step          mean ms    p95 ms")
    for step in (*detector.STEPS, "total"):
        print(f"  {step:10s} {steps[step]['mean']:10.1f} {steps[step]['p95']:9.1f}")
    print(f"  memory: {memory_loaded_mb:.0f} MB loaded, peak {summary['peak_memory_mb']:.0f} MB; "
          f"cpu {temp_start} -> {summary['cpu_temp_end_c']} C; throttled: {summary['throttled_end']}")
    print(f"  written: {out}/ (per_photo.csv, boxes.json, summary.json)")


if __name__ == "__main__":
    main()
