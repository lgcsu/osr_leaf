#!/usr/bin/env python3
"""Boxes from the extractors we already have: BioCLIP's and Pl@ntNet's own patch features. Run ON helena.

    venv/bin/python util/patch_boxes.py                    grade the boxers, save their boxes and the heads
    venv-convert/bin/python util/patch_boxes.py export     -> weights/<model>-patches.tflite, for boxing on the Pi

Per extractor, on the held-out day the other detectors are graded on:
    patch-cluster   no training: group a photo's patches by similarity, box each connected group
    patch-head      a small layer trained on the frozen patch vectors (hand boxes of the other days)
The existing Faster R-CNN is graded next to them. Boxes go to data/cache/boxes/patch-*.json, where
util/pi_pack_mixed.py picks them up. Knobs: HEAD_EPOCHS=80  RECOMPUTE=1 (re-read the patch vectors)
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "notebooks"))

import leaf_patches as lpt      # noqa: E402

RECOMPUTE = os.environ.get("RECOMPUTE") == "1"
THRESHOLDS = (0.3, 0.5, 0.7, 0.9)
RESULTS = ROOT / "results" / "detector"


def grade_table(label, pred, truth, thresholds=THRESHOLDS):
    import leaf_boxer as lb
    rows = []
    print(f"  {label}: {len(truth)} photos, {sum(len(b) for b in truth.values())} hand boxes")
    print("    score   predicted  matched  recall  precision  mean IoU")
    for thresh in thresholds:
        g = lb.grade(pred, truth, score_thresh=thresh)
        rows.append({"boxer": label, "score": thresh, **g})
        print(f"    {thresh:5.1f}  {g['predicted']:10d} {g['matched']:8d} {g['recall']:7.2f} {g['precision']:10.2f} "
              f"{g['mean_iou_matched']:9.2f}")
    return rows


def main():
    import leaf_boxer as lb
    print("[1/4] hand boxes and the split by capture day")
    boxes = lb.load_hand_boxes()
    train_keys, val_keys = lb.split_by_day(sorted(boxes))
    truth = {k: boxes[k] for k in val_keys}
    print("[2/4] the existing Faster R-CNN, for comparison")
    rows = grade_table("frcnn", lb.frcnn_predictions(val_keys), truth)
    for number, model_key in enumerate(("plantnet", "bioclip"), start=3):
        print(f"[{number}/4] {model_key}: patch vectors of {len(train_keys) + len(val_keys)} boxed photos")
        tokens = lpt.patch_tokens(model_key, train_keys + val_keys, recompute=RECOMPUTE)
        train_tokens, val_tokens = tokens[:len(train_keys)], tokens[len(train_keys):]
        print(f"  cluster ({model_key}): no training, {lpt.GRID} x {lpt.GRID} patches per photo")
        pred = {k: lpt.cluster_boxes(t) for k, t in zip(val_keys, val_tokens)}
        rows += grade_table(f"patch-cluster-{model_key}", pred, truth, thresholds=(0.5,))
        lpt.save_boxes(f"patch-cluster-{model_key}", pred)
        print(f"  head ({model_key}): trained on the {len(train_keys)} photos of the other days")
        head = lpt.train_head(train_tokens, [boxes[k] for k in train_keys], epochs=int(os.environ.get("HEAD_EPOCHS", 80)))
        lpt.save_head(head, model_key)
        pred = dict(zip(val_keys, lpt.head_boxes(head, val_tokens)))
        rows += grade_table(f"patch-head-{model_key}", pred, truth)
        lpt.save_boxes(f"patch-head-{model_key}", pred)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "grade_patches.json").write_text(json.dumps(rows, indent=1))
    print(f"\nSummary: 5 boxers graded on {len(val_keys)} photos; results/detector/grade_patches.json; "
          "boxes in data/cache/boxes/patch-*.json")
    print("  next: venv/bin/python util/pi_pack_mixed.py weights/<model>.tflite   (packs these boxes with the bundle)")


def export():
    # Needs torch, litert-torch and the model packages only (no pandas)
    done, failed = [], []
    for number, model_key in enumerate(("plantnet", "bioclip"), start=1):
        print(f"[{number}/2] {model_key}: extractor with a second output for the patch vectors")
        try:
            done.append(lpt.export_patches(model_key, recompute=RECOMPUTE).name)
        except Exception as error:                          # report and carry on with the other model
            print(f"    FAILED: {type(error).__name__}: {str(error)[:300]}")
            failed.append(model_key)
    print(f"\nSummary: {len(done)} converted ({', '.join(done) or 'none'}), {len(failed)} failed ({', '.join(failed) or 'none'})")
    print("  next: venv/bin/python util/pi_pack_mixed.py weights/<model>.tflite")


if __name__ == "__main__":
    if sys.argv[1:] not in ([], ["export"]):
        raise SystemExit(__doc__)
    export() if sys.argv[1:] else main()
