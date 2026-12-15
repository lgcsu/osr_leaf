#!/usr/bin/env python3
"""Identify plants on the device: photo -> embedding -> the five closest enrolled members -> one pick.

Reads a bundle made by util/pi_pack.py. Needs only numpy, pillow and ai-edge-litert.

    util/pi_identify.py data/pi/efficientnet_b0                  run the bundle's test images
    util/pi_identify.py data/pi/efficientnet_b0 --limit 20       only the first 20
    util/pi_identify.py data/pi/efficientnet_b0 --ask            a person picks from the five each time
    util/pi_identify.py data/pi/efficientnet_b0 --image a.jpg b.jpg      photos with no known answer
    util/pi_identify.py data/pi/efficientnet_b0 --scoring nn --threads 2 --cutoff 0.6
    util/pi_identify.py data/pi/efficientnet_b0 --demo --sample 3        walk through 3 random photos, step by step;
                                                                         each also saved as a picture in results/pi/demo/

Each run writes results/pi/<bundle>__<scoring>__<time>/ : predictions.csv (one row per photo),
comparison.csv (every scoring x 1 / 2 / 3 photos per identification, from the same embeddings) and
summary.json (accuracy, latency per stage, throughput, memory, device, and the conditions of the run:
OS, runtime versions, CPU settings, temperature, model checksum, how it was timed).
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
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "notebooks"))

import leaf_edge as le          # noqa: E402
import leaf_litert as ll        # noqa: E402

STAGES = ("load", "prep", "model", "score")     # decode the JPEG, resize + normalize, run the model, compare
WARMUP_RUNS = 3


def select(top, cutoff=None):
    # The automatic pick: the best match, or None ("not a known plant") when its score is under the cutoff.
    # A second look at the five candidates (a re-ranker) would replace this.
    member, score = top[0]
    return member if cutoff is None or score >= cutoff else None


def ask(top):
    # A person picks: 1-5 for a candidate, 0 for "none of these". Empty input takes the first.
    while True:
        answer = input(f"    your pick [1-{len(top)}, 0 = none of these, enter = 1]: ").strip() or "1"
        if answer.isdigit() and int(answer) <= len(top):
            return top[int(answer) - 1][0] if int(answer) else None
        print(f"    type a number from 0 to {len(top)}")


def identify(path, extractor, gallery, top_k, scoring):
    # -> (top_k candidates best first, all member scores, milliseconds per stage, the embedding)
    clock = [time.perf_counter()]
    image = Image.open(path).convert("RGB")
    clock.append(time.perf_counter())
    x = extractor.preprocess(image)
    clock.append(time.perf_counter())
    vector = ll.invoke(extractor.interp, x)[extractor.output].reshape(-1)
    emb = vector / (np.linalg.norm(vector) + 1e-9)
    clock.append(time.perf_counter())
    top, scores = gallery.top(emb, top_k, scoring)
    clock.append(time.perf_counter())
    return top, scores, {stage: (end - start) * 1000 for stage, start, end in zip(STAGES, clock, clock[1:])}, emb


def show_steps(path, truth, top, scores, ms, pick, extractor, gallery, bundle, scoring):
    # The demo view of one identification: each step with what it did and how long it took, then the five candidates
    with Image.open(path) as image:
        width, height = image.size
    steps = [("load", f"open and decode {path.name} ({width} x {height} px)"),
             ("prep", f"resize to {extractor.size[0]} x {extractor.size[1]}, normalize"),
             ("model", f"{bundle['model']} ({bundle['model_mb']:.1f} MB) -> embedding of {gallery.embs.shape[1]} numbers"),
             ("score", f"compare with {len(gallery.classes)} members, {len(gallery.embs)} enrolled photos ({scoring})")]
    for number, (stage, what) in enumerate(steps, start=1):
        print(f"    step {number}  {what:74s} {ms[stage]:8.1f} ms")
    low, high = float(scores.min()), float(scores.max())
    print(f"    the {len(top)} closest members:")
    for place, (member, score) in enumerate(top, start=1):
        bar = "#" * max(1, round(24 * (score - low) / (high - low + 1e-9)))
        print(f"      {place}. {member:14s} {score:7.3f}  {bar}" + ("   <- the right one" if member == truth else ""))
    verdict = "" if truth is None else "  (right)" if pick == truth else f"  (wrong: it is {truth})"
    print(f"    pick: {pick or 'unknown'}{verdict}     total {sum(ms.values()):.1f} ms")


def save_sheet(path, truth, top, pick, bundle_dir, out_file, caption):
    # The demo picture: the photo on the left, each candidate's reference photo on the right, best first.
    # The right member gets a green frame; the pick is marked under its score.
    from PIL import ImageDraw, ImageFont, ImageOps

    def font(size):
        try:
            return ImageFont.load_default(size=size)
        except Exception:                       # older Pillow: one fixed small font
            return ImageFont.load_default()

    side, pad, title_h, label_h = 220, 12, 32, 50
    photo = ImageOps.contain(Image.open(path).convert("RGB"), (2 * side, 2 * side))
    width = pad + photo.width + pad + len(top) * (side + pad)
    height = pad + title_h + max(photo.height, side + label_h) + pad + title_h
    sheet = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((pad, pad), f"photo: {path.name}" + (f"   (it is {truth})" if truth else ""), fill="black", font=font(18))
    y = pad + title_h
    sheet.paste(photo, (pad, y))
    x = pad + photo.width + pad
    missing = 0
    for place, (member, score) in enumerate(top, start=1):
        thumb_file = bundle_dir / "members" / f"{member}.jpg"
        if thumb_file.exists():
            thumb = ImageOps.contain(Image.open(thumb_file).convert("RGB"), (side, side))
            sheet.paste(thumb, (x + (side - thumb.width) // 2, y + (side - thumb.height) // 2))
        else:
            missing += 1
        right = member == truth
        draw.rectangle([x - 3, y - 3, x + side + 2, y + side + 2], outline="green" if right else "gray", width=5 if right else 1)
        draw.text((x, y + side + 8), f"{place}. {member}", fill="green" if right else "black", font=font(16))
        draw.text((x, y + side + 28), f"{score:.3f}" + ("   <- pick" if member == pick else ""), fill="black", font=font(14))
        x += side + pad
    draw.text((pad, height - pad - 22), caption, fill="black", font=font(16))
    out_file.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_file, quality=90)
    return missing


def compare(gallery, embs, truths, groups, extract_ms, shot_counts, seed=66):
    # Every scoring x every number of photos per identification, on the embeddings this run just made.
    # Several photos: the member scores of the photos are averaged, then ranked.
    # Latency of one identification = the measured load + prep + model time of each photo it used
    #                               + the measured scoring time of each, + the averaging.
    embs, extract_ms = np.asarray(embs), np.asarray(extract_ms)
    table = []
    for scoring in le.SCORINGS:
        scores, score_ms = [], []
        for emb in embs:
            start = time.perf_counter()
            scores.append(gallery.scores(emb, scoring))
            score_ms.append((time.perf_counter() - start) * 1000)
        scores, score_ms = np.asarray(scores, float), np.asarray(score_ms)
        for shots in shot_counts:
            sets = le.shot_sets(groups, shots, np.random.default_rng(seed))
            ranks, ms = [], []
            for rows, truth in zip(sets, truths):
                start = time.perf_counter()
                pooled = scores[rows].mean(axis=0)
                pool_ms = (time.perf_counter() - start) * 1000
                ranks.append(gallery.rank_of(pooled, truth))
                ms.append(extract_ms[rows].sum() + score_ms[rows].sum() + pool_ms)
            accuracy = le.summarize_ranks([rank for rank in ranks if rank is not None])
            timing = latency(ms)
            table.append({"scoring": scoring, "shots": shots, "identifications": accuracy["queries"],
                          "with_all_shots": sum(len(rows) == shots for rows in sets),
                          "rank5": accuracy["rank5"], "rank1": accuracy["rank1"], "mrr": accuracy["mrr"],
                          "score_ms_per_photo": float(score_ms.mean()),
                          "latency_ms_mean": timing["mean"], "latency_ms_p95": timing["p95"],
                          "identifications_per_second": 1000 / timing["mean"]})
    return table


def latency(values):
    values = np.asarray(values)
    return {"mean": float(values.mean()), "p50": float(np.percentile(values, 50)),
            "p95": float(np.percentile(values, 95)), "max": float(values.max())}


def clock_time():
    # Wall clock to the millisecond, for lining a run up with a recording of the power meter
    t = time.time()
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t)) + f".{int(t * 1000) % 1000:03d}"


def read_text(path):
    try:
        return Path(path).read_text().strip("\x00\n ")
    except OSError:
        return None


def cpu_temp():
    raw = read_text("/sys/class/thermal/thermal_zone0/temp")
    return int(raw) / 1000 if raw else None


def peak_memory_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024     # Linux reports kilobytes


def version_of(package):
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def field_of(path, key):
    # The value of a "KEY=value" or "Key:  value" line in a system file, or None
    for line in (read_text(path) or "").splitlines():
        if line.startswith(key):
            return line[len(key):].strip(' \t"')
    return None


def throttled():
    # Pi firmware flags: 0x0 = no under-voltage or throttling since boot. None when vcgencmd is not there.
    try:
        out = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True, timeout=5).stdout
        return out.strip().split("=")[-1] or None
    except (OSError, subprocess.SubprocessError):
        return None


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def conditions(args, bundle, extractor, model_path, temp_start):
    # What the run ran on and how it was timed: saved with every summary, so a number can be traced and repeated
    cpu = "/sys/devices/system/cpu/cpu0/cpufreq/"
    max_khz = read_text(cpu + "cpuinfo_max_freq")
    memory_kb = (field_of("/proc/meminfo", "MemTotal:") or "").split()
    fan = read_text("/sys/class/thermal/cooling_device0/cur_state")      # 0 = off; None when there is no fan device
    return {
        "command": " ".join(sys.argv), "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "host": platform.node(), "os": field_of("/etc/os-release", "PRETTY_NAME=") or platform.system(),
        "kernel": platform.release(), "page_size_kb": resource.getpagesize() / 1024,
        "cpu_count": os.cpu_count(), "cpu_governor": read_text(cpu + "scaling_governor"),
        "cpu_max_mhz": int(max_khz) / 1000 if max_khz else None,
        "memory_total_mb": int(memory_kb[0]) / 1024 if memory_kb else None,
        "load_average_1min": os.getloadavg()[0], "cpu_temp_start_c": temp_start,
        "fan_state": int(fan) if fan and fan.isdigit() else None, "throttled_start": throttled(),
        "python": platform.python_version(),
        "versions": {package: version_of(package) for package in ("ai-edge-litert", "numpy", "pillow")},
        "model_sha256": sha256(model_path),
        "model_input": {"shape": [int(v) for v in extractor.inp["shape"]], "dtype": np.dtype(extractor.inp["dtype"]).name},
        "xnnpack_refused": str(model_path) in ll.XNNPACK_REFUSED,
        "timer": "time.perf_counter", "warmup_runs": WARMUP_RUNS,
        "limit": args.limit, "sample": args.sample, "seed": args.seed,
        "bundle": {key: bundle.get(key) for key in ("catalogue", "variant", "preprocess", "enrolled_splits", "members",
                                                    "enrolled_images", "queries", "embedding_length", "packed")},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("bundle", type=Path, help="a folder made by util/pi_pack.py")
    parser.add_argument("--image", nargs="+", type=Path, help="identify these photos instead of the bundle's test images")
    parser.add_argument("--scoring", choices=le.SCORINGS, default="proto",
                        help="the scoring shown per photo; the comparison at the end covers all of them")
    parser.add_argument("--shots", type=int, nargs="+", default=[1, 2, 3],
                        help="photos per identification to compare (default 1 2 3); same member, same day")
    parser.add_argument("--top", type=int, default=5, help="candidates to return (default 5)")
    parser.add_argument("--cutoff", type=float, help="automatic pick says 'unknown' when the best score is below this "
                                                           "(cosine for proto / nn; a sum of two z-scores for proto+nn)")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--limit", type=int, help="stop after this many photos")
    parser.add_argument("--sample", type=int, help="identify this many photos drawn at random instead of the first ones")
    parser.add_argument("--seed", type=int, help="seed for --sample (default: a different draw each time)")
    parser.add_argument("--demo", action="store_true", help="show each step of every identification; no comparison table")
    parser.add_argument("--pause", type=float, default=0, help="seconds to wait between photos (for a recording)")
    parser.add_argument("--ask", action="store_true", help="a person picks from the candidates")
    parser.add_argument("-q", "--quiet", action="store_true", help="one line per photo instead of the candidate list")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "pi")
    args = parser.parse_args()

    bundle = json.loads((args.bundle / "bundle.json").read_text())
    device = read_text("/proc/device-tree/model") or platform.node()
    temp_start = cpu_temp()
    print(f"[1/4] bundle {bundle['name']}: {bundle['model']} ({bundle['model_mb']:.1f} MB), "
          f"catalogue {bundle['catalogue']}, packed {bundle['packed']}")
    print(f"      device: {device} ({platform.machine()}), python {platform.python_version()}, "
          f"threads {args.threads}, cpu {cpu_temp()} C")

    gallery = le.Gallery.load(args.bundle / "gallery.npz")
    prep = bundle["preprocess"]
    t0 = time.perf_counter()
    extractor = ll.LiteRTExtractor(args.bundle / "model.tflite", scale=prep["scale"], mean=prep["mean"],
                                   std=prep["std"], num_threads=args.threads)
    load_ms = (time.perf_counter() - t0) * 1000
    blank = np.zeros(extractor.inp["shape"], dtype=extractor.inp["dtype"])
    for _ in range(WARMUP_RUNS):
        ll.invoke(extractor.interp, blank)
    memory_loaded_mb = peak_memory_mb()
    print(f"[2/4] gallery: {len(gallery.classes)} members, {len(gallery.embs)} embeddings of length "
          f"{gallery.embs.shape[1]}; model loaded in {load_ms:.0f} ms, input {extractor.size}, "
          f"{WARMUP_RUNS} warm-up runs, memory so far {memory_loaded_mb:.0f} MB")
    run_conditions = conditions(args, bundle, extractor, args.bundle / "model.tflite", temp_start)
    if not args.demo:                           # the demo view stays short; summary.json has them either way
        print("      conditions of this run (saved in summary.json):")
        for key, value in run_conditions.items():
            print(f"        {key:18s} {value}")

    if args.image:
        photos = [(path, None, "") for path in args.image]
    else:
        with open(args.bundle / "queries.csv", newline="") as f:
            photos = [(args.bundle / row["image"], row["cls"], row.get("date", "")) for row in csv.DictReader(f)]
        if photos and not photos[0][2]:
            print("      note: queries.csv has no date column (older bundle): multi-shot groups are per member, not per member and day")
    total = len(photos)
    if args.sample and args.sample < total:
        drawn = np.random.default_rng(args.seed).choice(total, size=args.sample, replace=False)
        photos = [photos[i] for i in sorted(drawn)]
        print(f"      drew {len(photos)} of {total} photos at random (seed {args.seed})")
    photos = photos[:args.limit] if args.limit else photos
    print(f"[3/4] identifying {len(photos)} of {total} photos, {args.scoring} scoring, top {args.top}"
          + (f", cutoff {args.cutoff}" if args.cutoff is not None else "") + (", a person picks" if args.ask else ""))

    rows, missing = [], 0
    embs, groups = [], []
    photos_started = clock_time()
    print(f"      photos started  {photos_started}", flush=True)
    started = time.perf_counter()
    for number, (path, truth, day) in enumerate(photos, start=1):
        if not path.exists():
            print(f"  [{number}/{len(photos)}] {path}: file not found, skipped")
            missing += 1
            continue
        top, scores, ms, emb = identify(path, extractor, gallery, args.top, args.scoring)
        embs.append(emb)
        groups.append(f"{truth}|{day}")
        rank = gallery.rank_of(scores, truth) if truth else None
        total_ms = sum(ms.values())
        timing = "  ".join(f"{stage} {ms[stage]:.1f}" for stage in STAGES) + f"  = {total_ms:.1f} ms"

        if args.demo and not args.ask:
            print(f"\n  photo {number} of {len(photos)}")
        elif not args.quiet or args.ask:
            print(f"  [{number}/{len(photos)}] {path.name}" + (f"   truth: {truth}" if truth else ""))
            for place, (member, score) in enumerate(top, start=1):
                print(f"      {place}. {member:14s} {score:.3f}" + ("   <- truth" if member == truth else ""))
        pick = ask(top) if args.ask else select(top, args.cutoff)
        if args.demo and not args.ask:
            show_steps(path, truth, top, scores, ms, pick, extractor, gallery, bundle, args.scoring)
            sheet = args.out / "demo" / f"{bundle['name']}__{path.stem}.jpg"
            verdict_text = "" if truth is None else " (right)" if pick == truth else " (wrong)"
            no_photo = save_sheet(path, truth, top, pick, args.bundle, sheet,
                                  f"{bundle['name']} on {device}: {sum(ms.values()):.0f} ms, pick: {pick or 'unknown'}{verdict_text}")
            print(f"    picture: {sheet}" + (f"  ({no_photo} candidates without a member photo: repack the bundle)" if no_photo else ""))
            time.sleep(args.pause)
        verdict = "" if truth is None else "right" if pick == truth else "wrong"
        where = "" if truth is None else ("truth not enrolled" if rank is None else f"truth at rank {rank}")
        if args.demo and not args.ask:
            pass
        elif args.quiet and not args.ask:
            print(f"  [{number}/{len(photos)}] {path.name}: pick {pick or 'unknown'} {verdict} ({where})  {total_ms:.1f} ms")
        else:
            print(f"      pick: {pick or 'unknown'}" + (f"  {verdict} ({where})" if truth else "") + f"   {timing}")

        row = {"image": str(path), "truth": truth or "", "rank": rank or "", "pick": pick or "unknown",
               "pick_right": verdict}
        for place, (member, score) in enumerate(top, start=1):
            row[f"top{place}"], row[f"score{place}"] = member, round(score, 4)
        row.update({f"{stage}_ms": round(ms[stage], 2) for stage in STAGES})
        rows.append(row)
    wall_s = time.perf_counter() - started
    photos_finished = clock_time()
    print(f"      photos finished {photos_finished}  ({wall_s:.1f} s)", flush=True)

    if not rows:
        raise SystemExit("no photo was identified: nothing to summarize")

    stage_ms = {stage: latency([row[f"{stage}_ms"] for row in rows]) for stage in STAGES}
    stage_ms["total"] = latency([sum(row[f"{stage}_ms"] for stage in STAGES) for row in rows])
    with_truth = [row for row in rows if row["truth"]]
    known = [i for i, row in enumerate(rows) if row["truth"]]
    comparison = []
    if known and not args.demo:
        print(f"      comparing {len(le.SCORINGS)} scorings x {args.shots} photos per identification on {len(known)} photos with a known member")
        comparison = compare(gallery, [embs[i] for i in known], [rows[i]["truth"] for i in known], [groups[i] for i in known],
                             [sum(rows[i][f"{stage}_ms"] for stage in ("load", "prep", "model")) for i in known], args.shots)
    accuracy = le.summarize_ranks([row["rank"] for row in with_truth if row["rank"]])
    picks_right = sum(row["pick_right"] == "right" for row in with_truth)
    summary = {
        "bundle": bundle["name"], "model": bundle["model"], "model_mb": bundle["model_mb"],
        "scoring": args.scoring, "top": args.top, "cutoff": args.cutoff, "picked_by": "person" if args.ask else "top 1",
        "device": device, "machine": platform.machine(), "threads": args.threads,
        "photos": len(rows), "missing_files": missing, "truth_not_enrolled": sum(not row["rank"] for row in with_truth),
        "accuracy": accuracy, "picks_right": picks_right, "photos_with_truth": len(with_truth),
        "reference": bundle["reference"].get(args.scoring), "reference_queries_packed": bundle["queries"],
        "comparison": comparison, "latency_ms": stage_ms, "photos_per_second": 1000 / stage_ms["total"]["mean"],
        "model_load_ms": load_ms, "memory_after_load_mb": memory_loaded_mb, "peak_memory_mb": peak_memory_mb(),
        "cpu_temp_end_c": cpu_temp(), "wall_seconds": wall_s,
        "photos_started": photos_started, "photos_finished": photos_finished, "finished": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "throttled_end": throttled(), "conditions": run_conditions,
    }

    out = args.out / f"{bundle['name']}__{args.scoring}__{time.strftime('%Y%m%d-%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with open(out / "predictions.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    if comparison:
        with open(out / "comparison.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(comparison[0]))
            writer.writeheader()
            writer.writerows(comparison)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[4/4] wrote {out / 'predictions.csv'} ({len(rows)} rows), "
          + (f"{out / 'comparison.csv'} ({len(comparison)} rows) and " if comparison else "") + f"{out / 'summary.json'}")

    print(f"\nSummary: {bundle['name']}, {args.scoring} scoring, on {device}")
    print(f"  photos identified {len(rows)}, files missing {missing}")
    if accuracy["queries"]:
        print(f"  Rank-1 {accuracy['rank1']:.3f}   Rank-5 {accuracy['rank5']:.3f}   MRR {accuracy['mrr']:.3f}   "
              f"({accuracy['queries']} photos with an enrolled member)")
        reference = summary["reference"]
        if reference and reference["queries"]:
            same = "" if len(with_truth) == bundle["queries"] else "  (over all packed queries, not only the ones run here)"
            print(f"  packing machine: Rank-1 {reference['rank1']:.3f}   Rank-5 {reference['rank5']:.3f}   "
                  f"MRR {reference['mrr']:.3f}{same}")
        print(f"  pick ({summary['picked_by']}) right for {picks_right} of {len(with_truth)}")
    print("  latency (ms)      mean      p50      p95      max")
    for stage in STAGES + ("total",):
        s = stage_ms[stage]
        print(f"    {stage:8s} {s['mean']:9.1f} {s['p50']:8.1f} {s['p95']:8.1f} {s['max']:8.1f}")
    print(f"  throughput {summary['photos_per_second']:.1f} photos / s (one at a time)")
    if comparison:
        print("  comparison, same embeddings (latency = every photo used: load + prep + model + score)")
        print("    scoring    photos  Rank-5  Rank-1    MRR   mean ms   p95 ms   ids / s   with all photos")
        for c in comparison:
            if not c['identifications']:
                continue
            print(f"    {c['scoring']:9s} {c['shots']:6d} {c['rank5']:7.3f} {c['rank1']:7.3f} {c['mrr']:6.3f} "
                  f"{c['latency_ms_mean']:9.1f} {c['latency_ms_p95']:8.1f} {c['identifications_per_second']:9.2f}   "
                  f"{c['with_all_shots']} of {len(known)}")
    print(f"  memory: {memory_loaded_mb:.0f} MB after loading, {summary['peak_memory_mb']:.0f} MB peak")
    print(f"  cpu temperature at the end: {summary['cpu_temp_end_c']} C")


if __name__ == "__main__":
    main()
