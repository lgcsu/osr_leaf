#!/usr/bin/env python3
"""Step 3: identify plants with a bundle, on the Pi or the desktop.

    photo -> decode -> resize + normalize -> model -> compare with the gallery -> five candidates -> pick

    python 3_identify.py out/bundles/mobilenet_v3_small                 the bundle's test photos
    python 3_identify.py out/bundles/mobilenet_v3_small --limit 20      the first 20
    python 3_identify.py out/bundles/mobilenet_v3_small --demo --sample 3     3 random photos, step by step, each saved as a picture
    python 3_identify.py out/bundles/mobilenet_v3_small --image a.jpg b.jpg   photos with no known answer

Writes to --run-dir (default out/results/<bundle>__<time>/):
    predictions.csv   one row per photo: truth, rank, five candidates, ms per stage
    summary.json      accuracy, latency per stage, memory, every rule x 1 / 2 / 3 photos, and the run's conditions
"""
import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

import leaf

STAGES = ("decode", "prepare", "model", "match")
WARM_UP = 3


def identify(path, extractor, gallery, rule):
    # -> (member scores, embedding, ms per stage). Each stage timed on its own with perf_counter.
    clock = [time.perf_counter()]
    image = Image.open(path).convert("RGB")
    clock.append(time.perf_counter())
    x = extractor.prepare(image)
    clock.append(time.perf_counter())
    emb = extractor.run(x)
    clock.append(time.perf_counter())
    scores = gallery.scores(emb, rule)
    clock.append(time.perf_counter())
    return scores, emb, {stage: (end - start) * 1000 for stage, start, end in zip(STAGES, clock, clock[1:])}


def spread(values):
    values = np.asarray(values, float)
    return {"mean": float(values.mean()), "p50": float(np.percentile(values, 50)),
            "p95": float(np.percentile(values, 95)), "max": float(values.max())}


def clock_time():
    # Wall clock to the millisecond: lines a run up with a video of the power meter
    now = time.time()
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now)) + f".{int(now * 1000) % 1000:03d}"


def read(path):
    try:
        return Path(path).read_text().strip("\x00\n ")
    except OSError:
        return None


def cpu_temp():
    raw = read("/sys/class/thermal/thermal_zone0/temp")
    return int(raw) / 1000 if raw else None


def throttled():
    # Pi firmware flags; 0x0 = never throttled or under-voltage since boot. None off a Pi.
    try:
        return subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True, timeout=5).stdout.strip().split("=")[-1] or None
    except (OSError, subprocess.SubprocessError):
        return None


def peak_memory_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024     # Linux reports kB


def conditions(extractor, threads):
    # What the run ran on: saved with every summary so a number can be traced
    cpu = "/sys/devices/system/cpu/cpu0/cpufreq/"
    return {
        "command": " ".join(sys.argv),
        "device": read("/proc/device-tree/model") or platform.machine(), "machine": platform.machine(),
        "kernel": platform.release(), "python": platform.python_version(),
        "versions": {p: importlib.metadata.version(p) for p in ("ai-edge-litert", "numpy", "pillow")},
        "threads": threads, "cpu_count": os.cpu_count(), "cpu_governor": read(cpu + "scaling_governor"),
        "cpu_temp_start_c": cpu_temp(), "throttled_start": throttled(), "xnnpack": extractor.xnnpack,
        "model_sha256": hashlib.sha256(extractor.path.read_bytes()).hexdigest(),
        "model_input": [int(v) for v in extractor.inp["shape"]], "timer": "time.perf_counter", "warm_up_runs": WARM_UP,
    }


def show_steps(path, truth, top, ms, pick, extractor, gallery, meta):
    # The demo view: what each step did and how long it took, then the candidates
    with Image.open(path) as image:
        width, height = image.size
    steps = {"decode": f"open {path.name} ({width} x {height} px)",
             "prepare": f"resize to {extractor.size[0]} x {extractor.size[1]}, normalize",
             "model": f"{meta['model']} ({meta['model_mb']:.1f} MB) -> {gallery.embs.shape[1]} numbers",
             "match": f"compare with {len(gallery.members)} members, {len(gallery.embs)} enrolled photos"}
    for number, stage in enumerate(STAGES, start=1):
        print(f"    step {number}  {steps[stage]:62s} {ms[stage]:8.1f} ms")
    for place, (member, score) in enumerate(top, start=1):
        print(f"      {place}. {member:14s} {score:7.3f}" + ("   <- the right one" if member == truth else ""))
    verdict = "" if truth is None else "  (right)" if pick == truth else f"  (wrong: it is {truth})"
    print(f"    pick: {pick}{verdict}     total {sum(ms.values()):.1f} ms")


def save_sheet(path, truth, top, pick, bundle, out_file, caption):
    # The demo picture: the photo on the left, each candidate's member photo on the right, best first
    def font(size):
        try:
            return ImageFont.load_default(size=size)
        except TypeError:                               # older Pillow: one fixed small font
            return ImageFont.load_default()

    side, pad = 220, 12
    photo = ImageOps.contain(Image.open(path).convert("RGB"), (2 * side, 2 * side))
    sheet = Image.new("RGB", (pad + photo.width + pad + len(top) * (side + pad), 2 * pad + 64 + max(photo.height, side + 50)), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((pad, pad), f"photo: {path.name}" + (f"   (it is {truth})" if truth else ""), fill="black", font=font(18))
    sheet.paste(photo, (pad, pad + 32))
    x = pad + photo.width + pad
    for place, (member, score) in enumerate(top, start=1):
        thumb_file = bundle / "members" / f"{member}.jpg"
        if thumb_file.exists():
            thumb = ImageOps.contain(Image.open(thumb_file).convert("RGB"), (side, side))
            sheet.paste(thumb, (x + (side - thumb.width) // 2, pad + 32 + (side - thumb.height) // 2))
        right = member == truth
        draw.rectangle([x - 3, pad + 29, x + side + 2, pad + 34 + side], outline="green" if right else "gray", width=5 if right else 1)
        draw.text((x, pad + 40 + side), f"{place}. {member}", fill="green" if right else "black", font=font(16))
        draw.text((x, pad + 60 + side), f"{score:.3f}" + ("   <- pick" if member == pick else ""), fill="black", font=font(14))
        x += side + pad
    draw.text((pad, sheet.height - pad - 20), caption, fill="black", font=font(16))
    out_file.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_file, quality=90)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("bundle", type=Path, help="a folder made by 2_pack.py")
    parser.add_argument("--image", nargs="+", type=Path, help="identify these photos instead of the bundle's test photos")
    parser.add_argument("--rule", choices=leaf.RULES, default="proto+nn", help="the rule behind the pick (default proto+nn)")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--limit", type=int, help="stop after this many photos")
    parser.add_argument("--sample", type=int, help="this many photos drawn at random")
    parser.add_argument("--cutoff", type=float, help="pick 'unknown' when the best score is below this")
    parser.add_argument("--demo", action="store_true", help="show each step of every identification and save a picture of it")
    parser.add_argument("--pause", type=float, default=0, help="seconds between photos in the demo")
    parser.add_argument("-q", "--quiet", action="store_true", help="no line per photo")
    parser.add_argument("--run-dir", type=Path, help="where to write (default out/results/<bundle>__<time>/)")
    args = parser.parse_args()

    meta = json.loads((args.bundle / "bundle.json").read_text())
    run_dir = args.run_dir or leaf.RESULTS / f"{meta['name']}__{time.strftime('%Y%m%d-%H%M%S')}"
    gallery = leaf.Gallery.load(args.bundle / "gallery.npz")
    started = time.perf_counter()
    extractor = leaf.Extractor(args.bundle / "model.tflite", meta["preprocess"], args.threads)
    extractor.warm_up(WARM_UP)
    load_ms = (time.perf_counter() - started) * 1000
    run = conditions(extractor, args.threads)
    print(f"[1/3] bundle {meta['name']}: {meta['model']} ({meta['model_mb']:.1f} MB), {len(gallery.members)} members, "
          f"{len(gallery.embs)} enrolled photos")
    print(f"      on {run['device']} ({run['machine']}), {args.threads} threads, cpu {run['cpu_temp_start_c']} C, "
          f"XNNPACK {'on' if extractor.xnnpack else 'refused: built-in kernels, time not comparable'}; "
          f"loaded + {WARM_UP} warm-up runs in {load_ms:.0f} ms")

    if args.image:
        photos = [(path, None, "") for path in args.image]
    else:
        with open(args.bundle / "queries.csv", newline="") as f:
            photos = [(args.bundle / row["image"], row["cls"], row["date"]) for row in csv.DictReader(f)]
    packed = len(photos)
    if args.sample and args.sample < len(photos):
        photos = [photos[i] for i in sorted(np.random.default_rng().choice(len(photos), args.sample, replace=False))]
    photos = photos[:args.limit] if args.limit else photos
    print(f"[2/3] identifying {len(photos)} of {packed} photos, rule {args.rule}")

    rows, embs, missing = [], [], 0
    photos_started, wall = clock_time(), time.perf_counter()
    print(f"      photos started  {photos_started}", flush=True)
    for number, (path, truth, day) in enumerate(photos, start=1):
        if not path.exists():
            print(f"  [{number}/{len(photos)}] {path}: not found, skipped")
            missing += 1
            continue
        scores, emb, ms = identify(path, extractor, gallery, args.rule)
        top = gallery.top(scores)
        pick = top[0][0] if args.cutoff is None or top[0][1] >= args.cutoff else "unknown"
        rank = gallery.rank_of(scores, truth) if truth else None
        if args.demo:
            print(f"\n  photo {number} of {len(photos)}")
            show_steps(path, truth, top, ms, pick, extractor, gallery, meta)
            sheet = run_dir / "demo" / f"{path.stem}.jpg"
            save_sheet(path, truth, top, pick, args.bundle, sheet, f"{meta['name']} on {run['device']}: {sum(ms.values()):.0f} ms, pick: {pick}")
            print(f"    picture: {sheet}")
            time.sleep(args.pause)
        elif not args.quiet:
            where = "" if truth is None else f"  truth {truth} at rank {rank}"
            print(f"  [{number}/{len(photos)}] {path.name}: pick {pick}{where}  {sum(ms.values()):.1f} ms")
        row = {"image": path.name, "truth": truth or "", "group": f"{truth}|{day}", "rank": rank or "", "pick": pick}
        for place, (member, score) in enumerate(top, start=1):
            row[f"top{place}"], row[f"score{place}"] = member, round(score, 4)
        row.update({f"{stage}_ms": round(ms[stage], 3) for stage in STAGES})
        rows.append(row)
        embs.append(emb)
    wall_s = time.perf_counter() - wall
    photos_finished = clock_time()
    print(f"      photos finished {photos_finished}  ({wall_s:.1f} s)", flush=True)
    if not rows:
        raise SystemExit("no photo was identified")

    latency = {stage: spread([row[f"{stage}_ms"] for row in rows]) for stage in STAGES}
    latency["total"] = spread([sum(row[f"{stage}_ms"] for stage in STAGES) for row in rows])
    known = [i for i, row in enumerate(rows) if row["truth"]]
    comparison = []
    if known:               # every rule x 1 / 2 / 3 photos, from the embeddings just made
        comparison = leaf.rank_table(gallery, [embs[i] for i in known], [rows[i]["truth"] for i in known],
                                     [rows[i]["group"] for i in known],
                                     photo_ms=[sum(rows[i][f"{stage}_ms"] for stage in STAGES[:3]) for i in known])
    accuracy = leaf.summarize([row["rank"] for row in rows if row["rank"]])
    summary = {
        "bundle": meta["name"], "model": meta["model"], "model_mb": meta["model_mb"], "rule": args.rule,
        "photos": len(rows), "missing_files": missing, "accuracy": accuracy,
        "reference": meta["reference"].get(args.rule), "comparison": comparison,
        "latency_ms": latency, "photos_per_second": 1000 / latency["total"]["mean"],
        "model_load_ms": load_ms, "peak_memory_mb": peak_memory_mb(), "wall_seconds": wall_s,
        "photos_started": photos_started, "photos_finished": photos_finished,
        "cpu_temp_end_c": cpu_temp(), "throttled_end": throttled(), "conditions": run,
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "predictions.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[3/3] wrote {run_dir}/predictions.csv ({len(rows)} rows) and summary.json")

    print(f"\nSummary: {meta['name']} on {run['device']}, {len(rows)} photos, {missing} missing")
    if accuracy["queries"]:
        print(f"  {args.rule}: Rank-5 {accuracy['rank5']:.3f}   Rank-1 {accuracy['rank1']:.3f}   MRR {accuracy['mrr']:.3f}")
        reference = summary["reference"]
        if reference and reference["queries"] and len(known) == meta["queries"]:
            print(f"  packing machine: Rank-5 {reference['rank5']:.3f}   Rank-1 {reference['rank1']:.3f}")
    print("  latency (ms)      mean      p50      p95      max")
    for stage in STAGES + ("total",):
        s = latency[stage]
        print(f"    {stage:8s} {s['mean']:9.1f} {s['p50']:8.1f} {s['p95']:8.1f} {s['max']:8.1f}")
    print(f"  {summary['photos_per_second']:.1f} photos / s, peak memory {summary['peak_memory_mb']:.0f} MB, cpu {summary['cpu_temp_end_c']} C")
    if comparison and not args.demo:
        print("  every rule x photos per identification (latency = all photos used):")
        leaf.print_rank_table(comparison, indent="    ")


if __name__ == "__main__":
    main()
