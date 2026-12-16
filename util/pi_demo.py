#!/usr/bin/env python3
"""Demo: a few photos through a few models, with the boxes drawn. Reads bundles made by util/pi_pack_mixed.py.

For every bundle and photo: box the plants, cut each box out, embed the crops, score the gallery, then
    - print each step with its time, what every box looked like, and the top N members
    - save the photo with its boxes drawn (number, that crop's best member) in results/pi_mixed/demo/

    util/pi_demo.py data/pi_mixed/plantnet_vits-dyn data/pi_mixed/bioclip-dyn       3 random photos, both models
    util/pi_demo.py data/pi_mixed/plantnet_vits-dyn --sample 5 --seed 1 --top 3
    util/pi_demo.py data/pi_mixed/mobilenet_v3_small --boxer tiles --image some/photo.jpg
    util/pi_demo.py                                                                 every bundle in data/pi_mixed/

Boxers (--boxer; auto = the first one this bundle can run):
    head     the trained box head on the extractor's patch vectors (BioCLIP / Pl@ntNet bundles)
    cluster  the same patch vectors, grouped without training
    detect   the Faster R-CNN, with PyTorch (needs torch and torchvision)
    tiles    no boxer: an overlapping grid of tiles
    hand     the hand-drawn boxes (bundle photos only)
    or a desktop-made set from the bundle's extra_boxes.json, such as frcnn (bundle photos only)

Needs numpy, pillow and ai-edge-litert.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "notebooks"))
sys.path.insert(0, str(ROOT / "util"))

import leaf_detect as ldt       # noqa: E402
import leaf_edge as le          # noqa: E402
import leaf_litert as ll        # noqa: E402
import leaf_patches as lpt      # noqa: E402
from pi_identify_mixed import STAGES, embed, tile_boxes     # noqa: E402

AUTO_ORDER = ("head", "cluster", "detect", "tiles")
COLORS = ("#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#42d4f4", "#f032e6", "#bfef45")
WARMUP_RUNS = 3


def available_boxers(bundle_dir, extra_boxes):
    # what this bundle can run, in the order auto tries them
    have = lambda *names: all((bundle_dir / name).exists() for name in names)      # noqa: E731
    boxers = []
    if have("patches.tflite", "patch_head.npz"):
        boxers.append("head")
    if have("patches.tflite"):
        boxers.append("cluster")
    if have("detector.pth"):
        try:
            import torch, torchvision       # noqa: F401, E401
            boxers.append("detect")
        except ImportError:
            pass
    return boxers + ["tiles", "hand"] + sorted(extra_boxes)


def draw_boxes(image, preds, picks, hand, out_file, caption):
    # The demo picture: each box in its own color, with its number and that crop's best member
    photo = image.copy()
    draw = ImageDraw.Draw(photo)
    W, H = photo.size
    line = max(3, round(max(W, H) / 250))
    try:
        font = ImageFont.load_default(size=max(14, round(max(W, H) / 45)))
    except Exception:                           # older Pillow: one fixed small font
        font = ImageFont.load_default()
    for box in hand:                            # hand boxes: thin white, under the predictions
        draw.rectangle([box[1] * W, box[2] * H, box[3] * W, box[4] * H], outline="white", width=max(1, line // 3))
    for number, (pred, pick) in enumerate(zip(preds, picks), start=1):
        color = COLORS[(number - 1) % len(COLORS)]
        x1, y1, x2, y2 = pred[1] * W, pred[2] * H, pred[3] * W, pred[4] * H
        draw.rectangle([x1, y1, x2, y2], outline=color, width=line)
        label = f" {number}: {pick} "
        left, top, right, bottom = draw.textbbox((x1, y1), label, font=font)
        draw.rectangle([left, top, right, bottom + line], fill=color)
        draw.text((x1, y1), label, fill="white", font=font)
    left, top, right, bottom = draw.textbbox((line, H), caption, font=font, anchor="ld")
    draw.rectangle([0, top - line, right + line, H], fill="black")
    draw.text((line, H), caption, fill="white", font=font, anchor="ld")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    photo.save(out_file, quality=90)


def show_top(order, merged, classes, top, truth):
    low, high = float(merged.min()), float(merged.max())
    for place, j in enumerate(order[:top], start=1):
        bar = "#" * max(1, round(24 * (merged[j] - low) / (high - low + 1e-9)))
        mark = "   <- in the photo" if classes[j] in truth else ""
        print(f"      {place}. {classes[j]:14s} {merged[j]:7.3f}  {bar}{mark}")


parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("bundles", nargs="*", type=Path, help="folders made by util/pi_pack_mixed.py (default: all in data/pi_mixed/)")
parser.add_argument("--image", nargs="+", type=Path, help="identify these photos instead of a sample of the bundle's")
parser.add_argument("--sample", type=int, default=3, help="photos drawn at random from the bundle (default 3)")
parser.add_argument("--seed", type=int, help="seed for --sample (default: a different draw each time)")
parser.add_argument("--boxer", default="auto", help="auto, head, cluster, detect, tiles, hand, or a set in extra_boxes.json")
parser.add_argument("--top", type=int, default=5, help="members to list per photo (default 5)")
parser.add_argument("--scoring", choices=le.SCORINGS, default="proto+nn")
parser.add_argument("--score", type=float, default=0.5, help="keep boxes at or above this score (default 0.5)")
parser.add_argument("--max-boxes", type=int, default=4, help="most boxes used per photo (default 4)")
parser.add_argument("--tiles", type=int, default=2, help="tiles per side for the tiles boxer (default 2)")
parser.add_argument("--threads", type=int, default=4)
parser.add_argument("--hand", action="store_true", help="also draw the hand boxes, thin and white (bundle photos only)")
parser.add_argument("--pause", type=float, default=0, help="seconds to wait between photos (for a recording)")
parser.add_argument("--out", type=Path, default=ROOT / "results" / "pi_mixed" / "demo")


def main():
    args = parser.parse_args()
    bundles = args.bundles or sorted(p.parent for p in (ROOT / "data" / "pi_mixed").glob("*/mixed.json"))
    if not bundles:
        raise SystemExit("no bundle given and none in data/pi_mixed/: make one with util/pi_pack_mixed.py")
    print(f"[1/3] demo: {len(bundles)} model(s): {', '.join(b.name for b in bundles)}")

    # the same photos for every model: drawn once, from the first bundle
    if args.image:
        chosen = [{"image": str(path), "members": "", "path": path} for path in args.image]
        print(f"      {len(chosen)} photo(s) from --image (members not known: nothing is marked as in the photo)")
    else:
        with open(bundles[0] / "queries.csv", newline="") as f:
            queries = list(csv.DictReader(f))
        drawn = np.random.default_rng(args.seed).choice(len(queries), size=min(args.sample, len(queries)), replace=False)
        chosen = [queries[i] for i in sorted(drawn)]
        print(f"      {len(chosen)} of {len(queries)} photos drawn from {bundles[0].name}/queries.csv "
              f"(seed {args.seed if args.seed is not None else 'random'})")
    for photo in chosen:
        print(f"        {photo['image']}")

    table, pictures, skipped = [], 0, 0             # table: one row per model and photo, for the summary
    for bundle_number, bundle_dir in enumerate(bundles, start=1):
        bundle = json.loads((bundle_dir / "mixed.json").read_text())
        extra_path = bundle_dir / "extra_boxes.json"
        extra_boxes = json.loads(extra_path.read_text()) if extra_path.exists() else {}
        hand_boxes = json.loads((bundle_dir / "hand_boxes.json").read_text())
        can = available_boxers(bundle_dir, extra_boxes)
        boxer = next(b for b in AUTO_ORDER if b in can) if args.boxer == "auto" else args.boxer
        if boxer not in can:
            print(f"[2/3] model {bundle_number}/{len(bundles)} {bundle['name']}: no boxer '{boxer}' here (it has {', '.join(can)}), skipped")
            skipped += len(chosen)
            continue
        if args.image and (boxer == "hand" or boxer in extra_boxes):
            raise SystemExit(f"boxer '{boxer}' has boxes for the bundle's own photos only: use head, cluster, detect or tiles with --image")
        print(f"\n[2/3] model {bundle_number}/{len(bundles)}: {bundle['name']} ({bundle['model']}, {bundle['model_mb']:.1f} MB), boxer: {boxer}"
              + (f" (auto; this bundle can run {', '.join(can)})" if args.boxer == "auto" else ""))

        gallery = le.Gallery.load(bundle_dir / "gallery.npz")
        classes = [str(c) for c in gallery.classes]
        prep = dict(scale=bundle["preprocess"]["scale"], mean=bundle["preprocess"]["mean"], std=bundle["preprocess"]["std"],
                    num_threads=args.threads)
        t0 = time.perf_counter()
        extractor = ll.LiteRTExtractor(bundle_dir / "model.tflite", **prep)
        for _ in range(WARMUP_RUNS):
            ll.invoke(extractor.interp, np.zeros(extractor.inp["shape"], dtype=extractor.inp["dtype"]))
        print(f"      extractor loaded and warmed up in {(time.perf_counter() - t0) * 1000:.0f} ms; "
              f"gallery: {len(classes)} members, {len(gallery.embs)} enrolled photos")
        patcher, patch_head, detector = None, None, None
        t0 = time.perf_counter()
        if boxer in ("head", "cluster"):
            patcher = ll.LiteRTExtractor(bundle_dir / "patches.tflite", **prep)
            for _ in range(WARMUP_RUNS):
                ll.invoke(patcher.interp, np.zeros(patcher.inp["shape"], dtype=patcher.inp["dtype"]))
            patch_head = dict(np.load(bundle_dir / "patch_head.npz")) if boxer == "head" else None
            print(f"      patch model ({patcher.size_mb:.1f} MB) loaded in {(time.perf_counter() - t0) * 1000:.0f} ms")
        elif boxer == "detect":
            detector = ldt.TorchFrcnn(bundle_dir / "detector.pth", args.threads)
            detector(Image.new("RGB", (1024, 768), ldt.GRAY))
            print(f"      Faster R-CNN ({detector.size_mb:.1f} MB, PyTorch) loaded in {(time.perf_counter() - t0) * 1000:.0f} ms")

        for photo_number, photo in enumerate(chosen, start=1):
            path = photo.get("path") or bundle_dir / photo["image"]
            print(f"\n  photo {photo_number}/{len(chosen)}: {path.name}")
            if not path.exists():
                print(f"    file not found in this bundle ({path}), skipped")
                skipped += 1
                continue
            truth = {m for m in photo["members"].split("|") if m in classes}
            hand = hand_boxes.get(photo["image"], []) if not args.image else []
            ms = dict.fromkeys(STAGES, 0.0)

            t0 = time.perf_counter()
            image = Image.open(path).convert("RGB")
            ms["load"] = (time.perf_counter() - t0) * 1000
            print(f"    step 1  open and decode ({image.width} x {image.height} px) {ms['load']:44.1f} ms")

            # boxes as [score, x1, y1, x2, y2], sides as shares of the photo
            t0 = time.perf_counter()
            if boxer in ("head", "cluster"):
                _, tokens = lpt.split_outputs(ll.invoke(patcher.interp, patcher.preprocess(image)))
                preds = (lpt.cluster_boxes(tokens) if boxer == "cluster" else
                         lpt.numpy_head_boxes(patch_head, tokens, args.score))[:args.max_boxes]
            elif boxer == "detect":
                preds = detector(image, args.score, args.max_boxes)
            elif boxer == "tiles":
                preds = [[1.0, *box] for box in tile_boxes(args.tiles)]
            elif boxer == "hand":
                preds = [[1.0, *box[1:]] for box in hand]
            else:
                preds = [p for p in extra_boxes[boxer].get(photo["image"], []) if p[0] >= args.score][:args.max_boxes]
            ms["detect"] = (time.perf_counter() - t0) * 1000
            made = "read from the bundle (made on the desktop)" if boxer == "hand" or boxer in extra_boxes else "made here"
            print(f"    step 2  box the plants ({boxer}): {len(preds)} box(es), {made} {ms['detect']:21.1f} ms")
            if not preds:
                print("            no box: the whole frame is used instead")

            # tiles keep the whole frame too; other boxers fall back to it when they find nothing
            t0 = time.perf_counter()
            if boxer == "tiles":
                crops = [image] + [image.crop((round(p[1] * image.width), round(p[2] * image.height),
                                               round(p[3] * image.width), round(p[4] * image.height))) for p in preds]
            else:
                crops = [ldt.crop_box(image, p[1:]) for p in preds] or [image]
            ms["prep"] = (time.perf_counter() - t0) * 1000

            merged, picks, best = None, [], []
            for crop in crops:
                scores = gallery.scores(embed(crop, extractor, ms), args.scoring)
                picks.append(classes[int(np.argmax(scores))])
                best.append(float(scores.max()))
                merged = scores if merged is None else np.maximum(merged, scores)
            print(f"    step 3  cut and embed {len(crops)} crop(s), resized to {extractor.size[0]} x {extractor.size[1]} "
                  f"{ms['prep'] + ms['model']:30.1f} ms")
            t0 = time.perf_counter()
            order = np.argsort(-merged)
            ms["score"] = (time.perf_counter() - t0) * 1000
            print(f"    step 4  rank {len(classes)} members by their best crop ({args.scoring})")

            whole_first = boxer == "tiles" or not preds
            if whole_first:
                print(f"      whole frame -> {picks[0]} ({best[0]:.3f})")
            for number, (pred, pick, score) in enumerate(zip(preds, picks[whole_first:], best[whole_first:]), start=1):
                print(f"      box {number}: x {pred[1]:.2f}-{pred[3]:.2f}, y {pred[2]:.2f}-{pred[4]:.2f}, box score {pred[0]:.2f} "
                      f"-> {pick} ({score:.3f})" + ("   <- in the photo" if pick in truth else ""))
            print(f"    top {args.top}:")
            show_top(order, merged, classes, args.top, truth)
            top = [classes[j] for j in order[:args.top]]
            hits = len(truth & set(top))
            total_ms = sum(ms.values())
            if truth:
                print(f"    in the photo: {', '.join(sorted(truth))}; {hits} of {len(truth)} in the top {args.top}")
            print(f"    total {total_ms:.1f} ms")

            out_file = args.out / f"{bundle['name']}__{path.stem}__{boxer}.jpg"
            draw_boxes(image, preds, picks[whole_first:], hand if args.hand else [], out_file,
                       f" {bundle['name']}, {boxer}: {len(preds)} box(es). top {args.top}: {', '.join(top)} ")
            pictures += 1
            print(f"    picture: {out_file}")
            table.append((path.name, bundle["name"], boxer, len(preds), f"{hits}/{len(truth)}" if truth else "-", total_ms, top))
            if args.pause and not (bundle_number == len(bundles) and photo_number == len(chosen)):
                time.sleep(args.pause)

    print(f"\n[3/3] summary: {len(table)} identification(s), {pictures} picture(s) in {args.out}, {skipped} skipped")
    print(f"  {'photo':32s} {'model':26s} {'boxer':10s} {'boxes':>5s} {'found':>5s} {'ms':>8s}  top {args.top}")
    for name, model, boxer, n_boxes, found, total_ms, top in sorted(table):
        print(f"  {name[:32]:32s} {model[:26]:26s} {boxer[:10]:10s} {n_boxes:5d} {found:>5s} {total_ms:8.1f}  {' '.join(top)}")


if __name__ == "__main__":
    main()
