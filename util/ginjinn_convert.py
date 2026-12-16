#!/usr/bin/env python3
"""GinJinn2's trained detector -> two LiteRT files the Pi can run. Run ON the GPU desktop, in venv-convert:

    venv-convert/bin/python util/ginjinn_convert.py                      convert, then check against GinJinn2's own boxes
    venv-convert/bin/python util/ginjinn_convert.py --into data/pi_mixed/bioclip-dyn     ... and copy into that bundle
    venv-convert/bin/python util/ginjinn_convert.py --check 0            convert only

Reads   data/ginjinn/leaf_project/outputs/model_final.pth   (and, for the check, data/ginjinn/predictions/*.json)
Writes  weights/ginjinn_backbone.tflite, weights/ginjinn_head.tflite, weights/ginjinn.json

The network is rebuilt in plain PyTorch (notebooks/leaf_rcnn.py), so Detectron2 is not needed here.
Written 2026-12-15, not run yet: the check at the end is what says whether the rebuild is right.
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "notebooks"))

import numpy as np              # noqa: E402
from PIL import Image           # noqa: E402

import leaf_detect as ldt       # noqa: E402
import leaf_rcnn as lr          # noqa: E402

GJ = ROOT / "data" / "ginjinn"
FILES = ("ginjinn_backbone.tflite", "ginjinn_head.tflite", "ginjinn.json")


def desktop_boxes(folder):
    # GinJinn2's own predictions -> {file name: [[score, x1, y1, x2, y2] as shares of the photo]}
    found = sorted(p for p in Path(folder).rglob("*.json") if "cropped" not in p.name)
    if not found:
        return None, {}
    coco = json.loads(found[0].read_text())
    info = {im["id"]: im for im in coco["images"]}
    out = {}
    for a in coco["annotations"]:
        im = info[a["image_id"]]
        if "width" not in im:
            continue
        x, y, w, h = a["bbox"]
        out.setdefault(Path(im["file_name"]).name, []).append(
            [float(a.get("score", 1.0)), x / im["width"], y / im["height"], (x + w) / im["width"], (y + h) / im["height"]])
    return found[0], out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", type=Path, default=GJ / "leaf_project" / "outputs" / "model_final.pth")
    parser.add_argument("--out", type=Path, default=ROOT / "weights")
    parser.add_argument("--side", type=int, default=lr.DEFAULTS["side"],
                        help="input square in pixels, a multiple of 64 (default 1088: a 4:3 photo at short side 800)")
    parser.add_argument("--short", type=int, default=lr.DEFAULTS["short"], help="short side the photo is resized to (default 800)")
    parser.add_argument("--batch", type=int, default=lr.DEFAULTS["batch"], help="proposals per head call (default 100)")
    parser.add_argument("--stride-in-3x3", action="store_true", help="for a backbone trained with the stride in the 3x3 conv")
    parser.add_argument("--check", type=int, default=20, help="photos to compare with GinJinn2's own boxes (0: skip)")
    parser.add_argument("--images", type=Path, default=GJ / "all_images")
    parser.add_argument("--predictions", type=Path, default=GJ / "predictions")
    parser.add_argument("--into", type=Path, nargs="*", default=[], help="bundle folders to copy the three files into")
    parser.add_argument("--recompute", action="store_true", help="convert again even if the .tflite files exist")
    args = parser.parse_args()
    if args.side % 64:
        raise SystemExit(f"--side {args.side} is not a multiple of 64")

    backbone_path, head_path, cfg_path = (args.out / name for name in FILES)
    cfg = {**lr.DEFAULTS, "side": args.side, "short": args.short, "batch": args.batch}

    print(f"[1/5] weights {args.weights}")
    if not args.weights.exists():
        raise SystemExit("      not found: train first (scripts/helena_ginjinn.sh train)")
    if backbone_path.exists() and head_path.exists() and not args.recompute:
        print(f"      {backbone_path.name} and {head_path.name} exist: conversion skipped (--recompute to redo)")
    else:
        import torch
        import litert_torch
        saved = torch.load(args.weights, map_location="cpu", weights_only=False)
        state = saved.get("model", saved)
        print(f"      {len(state)} tensors, {sum(np.prod(np.shape(v)) for v in state.values()) / 1e6:.1f} M values, "
              f"torch {torch.__version__}, litert-torch {getattr(litert_torch, '__version__', '?')}")

        print("[2/5] rebuild the network and load the weights")
        backbone, head, report = lr.build_parts(state, stride_in_1x1=not args.stride_in_3x3)
        print(f"      classes {report['classes']}, anchor shapes per cell {report['anchors_per_cell']}")
        print(f"      tensors in the checkpoint that the rebuild does not use: {len(report['unused'])}")
        for key in report["unused"]:
            print(f"        {key}")
        if report["missing"]:
            print(f"      MISSING from the checkpoint ({len(report['missing'])}):")
            for key in report["missing"]:
                print(f"        {key}")
            raise SystemExit("      the rebuild does not match this checkpoint: nothing was written")
        if report["anchors_per_cell"] != len(cfg["ratios"]):
            raise SystemExit(f"      expected {len(cfg['ratios'])} anchor shapes per cell: nothing was written")
        if report["classes"] != 1:      # GinJinn2 kept the template's class count; our one class, plant, is the first
            print(f"      the head has {report['classes']} class slots: only the first (plant) is read, the rest count as not-plant")

        print(f"[3/5] convert (input {args.side} x {args.side}, head batch {args.batch})")
        args.out.mkdir(parents=True, exist_ok=True)
        for part, sample, path in ((backbone, torch.randn(1, 3, args.side, args.side), backbone_path),
                                   (head, torch.randn(args.batch, 256, lr.POOL, lr.POOL), head_path)):
            t0 = time.perf_counter()
            with torch.inference_mode():
                shapes = [tuple(t.shape) for t in part(sample)]
            litert_torch.convert(part, (sample,)).export(str(path))
            print(f"      {path.name}: {path.stat().st_size / 1e6:.1f} MB in {time.perf_counter() - t0:.0f} s, "
                  f"{len(shapes)} outputs {shapes[:2]} ...")
    cfg_path.write_text(json.dumps(cfg, indent=2))
    print(f"      {cfg_path.name}: written")

    print(f"[4/5] check against GinJinn2's own boxes ({args.check} photos)")
    if not args.check:
        print("      skipped (--check 0)")
    else:
        source, theirs = desktop_boxes(args.predictions)
        names = sorted(name for name in theirs if (args.images / name).exists())[:args.check]
        if not names:
            print(f"      no predictions with photos found under {args.predictions} and {args.images}: skipped")
        else:
            print(f"      predictions: {source}")
            detector = lr.LiteRTGinjinn(backbone_path, head_path, cfg)
            overlaps, ours_n, theirs_n, total_ms = [], 0, 0, []
            for number, name in enumerate(names, start=1):
                preds, ms, n_proposals = detector(Image.open(args.images / name), score_thresh=0.5)
                want = [p for p in theirs[name] if p[0] >= 0.5]
                best = [max((ldt.iou(t[1:], p[1:]) for p in preds), default=0.0) for t in want]
                overlaps += best
                ours_n, theirs_n = ours_n + len(preds), theirs_n + len(want)
                total_ms.append(sum(ms.values()))
                print(f"      [{number}/{len(names)}] {name}: {n_proposals} proposals, ours {len(preds)}, GinJinn2 {len(want)}, "
                      f"its boxes found at IoU 0.5: {sum(v >= 0.5 for v in best)}, {total_ms[-1]:.0f} ms", flush=True)
            if overlaps:
                print(f"      GinJinn2 boxes (score >= 0.5): {theirs_n}; ours: {ours_n}; mean best IoU {np.mean(overlaps):.3f}; "
                      f"found at IoU 0.5: {np.mean(np.array(overlaps) >= 0.5):.1%}, at 0.9: {np.mean(np.array(overlaps) >= 0.9):.1%}")
                print("      a faithful conversion finds nearly all at 0.9; far fewer means the rebuild differs "
                      "(try --stride-in-3x3, or compare the resize and anchor settings with GinJinn2's config)")
            print(f"      mean time here: {np.mean(total_ms):.0f} ms per photo (desktop CPU, not the Pi)")

    print(f"[5/5] copy into bundles ({len(args.into)})")
    for folder in args.into:
        if not (folder / "mixed.json").exists():
            print(f"      {folder}: no mixed.json, not a mixed bundle: skipped")
            continue
        for path in (backbone_path, head_path, cfg_path):
            shutil.copy2(path, folder / path.name)
        print(f"      {folder}: {', '.join(FILES)} copied")
    sizes = " + ".join(f"{p.stat().st_size / 1e6:.0f}" for p in (backbone_path, head_path) if p.exists())
    print(f"Summary: {backbone_path.name} + {head_path.name} ({sizes} MB) and {cfg_path.name} in {args.out}; "
          f"copied into {len(args.into)} bundle(s). Next: sync to the Pi, then util/pi_ginjinn.py <bundle>.")


if __name__ == "__main__":
    main()
