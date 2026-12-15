# Learned plant boxes for the photos nobody boxed (experiment, 09_auto_boxes.ipynb).
#
# The hand boxes on the mixed photos train a one-class "plant" detector. It is graded against hand boxes
# from capture days it never saw, then used to box the single-member photos.
#
# Every box here is [x1, y1, x2, y2] as FRACTIONS of the image (0..1), so it fits any size of the same photo.
# A prediction is [score, x1, y1, x2, y2].
import json
import time
from concurrent.futures import ThreadPoolExecutor
from math import ceil, cos, floor, radians, sin
from pathlib import Path

import numpy as np
from PIL import Image

import leaf_cache as lc
import leaf_data as ld
import leaf_ginjinn as lg

EXPORT = lc.DATA_DIR / "boxes" / "leaf_boxes_2026-12-13_json_min.json"
WEIGHTS = lc.WEIGHTS_DIR / "frcnn_plant.pth"
GRAY = (128, 128, 128)
MARGIN = 0.1            # same margin as util/make_crops.py
MIN_SIDE = 0.01         # hand boxes thinner than 1% of the image are stray clicks


# ----- Hand boxes -----

def load_hand_boxes(export=EXPORT):
    # -> {image key: [box, ...]} for every boxed photo. A tilted box becomes the upright box around it.
    out, n, tilted, tiny = {}, 0, 0, 0
    for task in json.loads(Path(export).read_text()):
        boxes = []
        for b in task.get("box") or []:
            W, H = b["original_width"], b["original_height"]
            x, y, w, h = b["x"] / 100 * W, b["y"] / 100 * H, b["width"] / 100 * W, b["height"] / 100 * H
            t = radians(b.get("rotation") or 0)
            xs = [x, x + w * cos(t), x + w * cos(t) - h * sin(t), x - h * sin(t)]
            ys = [y, y + w * sin(t), y + w * sin(t) + h * cos(t), y + h * cos(t)]
            box = [max(0, min(xs)) / W, max(0, min(ys)) / H, min(W, max(xs)) / W, min(H, max(ys)) / H]
            tilted += bool(b.get("rotation"))
            if min(box[2] - box[0], box[3] - box[1]) < MIN_SIDE:
                tiny += 1
                continue
            boxes.append(box)
        if boxes:
            out[f"{ld.FULL_SET}/{task['source']}"] = boxes
            n += len(boxes)
    print(f"hand boxes: {n} on {len(out)} photos ({tilted} tilted -> upright, {tiny} tiny dropped)  <- {Path(export).name}")
    return out


def split_by_day(keys, val_frac=0.2, seed=66):
    # Whole capture days go to one side, so the detector is graded on days it never saw
    day = lambda k: Path(k).name[:10]
    days = sorted({day(k) for k in keys})
    rng = np.random.default_rng(seed)
    val_days = set(rng.choice(days, max(1, round(len(days) * val_frac)), replace=False).tolist())
    train = [k for k in keys if day(k) not in val_days]
    val = [k for k in keys if day(k) in val_days]
    print(f"split by day: {len(days)} days -> train {len(train)} photos, val {len(val)} photos (val days: {sorted(val_days)})")
    return train, val


# ----- Grading against hand boxes -----

def iou(a, b):
    # Overlap of two boxes: shared area / combined area
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def grade(pred, truth, score_thresh=0.5, iou_thresh=0.5):
    # pred: {key: [prediction, ...]}   truth: {key: [box, ...]}
    # Predictions go in score order; each claims the free hand box it overlaps most, if that is enough.
    matched, n_pred, n_truth, ious = 0, 0, 0, []
    for key, boxes in truth.items():
        free = list(boxes)
        n_truth += len(boxes)
        preds = sorted((p for p in pred.get(key, []) if p[0] >= score_thresh), reverse=True)
        n_pred += len(preds)
        for p in preds:
            if not free:
                break
            best = max(free, key=lambda t: iou(p[1:], t))
            v = iou(p[1:], best)
            if v >= iou_thresh:
                matched += 1
                ious.append(v)
                free.remove(best)
    return {"photos": len(truth), "hand_boxes": n_truth, "predicted": n_pred, "matched": matched,
            "recall": matched / n_truth if n_truth else float("nan"),
            "precision": matched / n_pred if n_pred else float("nan"),
            "mean_iou_matched": float(np.mean(ious)) if ious else float("nan")}


# ----- Choosing one box per photo, and cropping -----

def pick_top(preds, score_thresh=0.5):
    # The most confident box
    preds = [p for p in preds if p[0] >= score_thresh]
    return max(preds)[1:] if preds else None


def pick_union(preds, score_thresh=0.5):
    # One box around every confident box: for a plant the detector found in pieces
    boxes = [p[1:] for p in preds if p[0] >= score_thresh]
    if not boxes:
        return None
    return [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]


def center_box(frac=0.6):
    # The middle frac of each side: the no-model baseline
    return [(1 - frac) / 2, (1 - frac) / 2, (1 + frac) / 2, (1 + frac) / 2]


def square(img):
    # Center on a gray square
    side = max(img.size)
    out = Image.new("RGB", (side, side), GRAY)
    out.paste(img, ((side - img.width) // 2, (side - img.height) // 2))
    return out


def center_square(img):
    # The middle square: the short side whole, the long side cut equally at both ends
    side = min(img.size)
    left, top = (img.width - side) // 2, (img.height - side) // 2
    return img.crop((left, top, left + side, top + side))


def box_cropper(boxes, margin=MARGIN):
    # boxes: {key: box or None}. Same rule as the hand crops: margin, then a gray square.
    # A photo with no box (or not in boxes) is returned whole.
    def crop(img, key):
        box = boxes.get(key)
        if box is None:
            return img
        W, H = img.size
        x1, y1, x2, y2 = box
        mx, my = margin * (x2 - x1), margin * (y2 - y1)
        cut = img.crop((floor(max(0, x1 - mx) * W), floor(max(0, y1 - my) * H),
                        ceil(min(1, x2 + mx) * W), ceil(min(1, y2 + my) * H)))
        return square(cut)
    return crop


# ----- Option 1: Faster R-CNN (torchvision, in the notebook's own environment) -----

def build_model(pretrained=True):
    # Faster R-CNN, MobileNetV3 backbone, COCO weights, with its head swapped for two classes: background, plant
    from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    model = fasterrcnn_mobilenet_v3_large_fpn(weights="DEFAULT" if pretrained else None,
                                              weights_backbone="DEFAULT" if pretrained else None)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, 2)
    return model


def prepare_variants(keys, max_side=ld.MAX_SIDE, adjust="none", workers=8):
    # Make the resized copy of every photo that has none yet, with progress, so later steps never stall on it
    todo = [k for k in keys if not ld.variant_path(k, max_side, adjust).exists()]
    print(f"resized copies: {len(keys) - len(todo)} cached, {len(todo)} to make", flush=True)
    t0 = time.time()
    with ThreadPoolExecutor(workers) as pool:
        for i, _ in enumerate(pool.map(lambda k: ld.load_variant(k, max_side, adjust), todo), start=1):
            if i % 50 == 0 or i == len(todo):
                print(f"    {i}/{len(todo)} resized ({time.time() - t0:.0f} s)", flush=True)


class BoxDataset:
    # (image tensor, {"boxes", "labels"}) per photo, with a random left-right flip
    def __init__(self, keys, boxes, max_side=ld.MAX_SIDE, adjust="none", flip=True):
        self.keys, self.boxes, self.max_side, self.adjust, self.flip = list(keys), boxes, max_side, adjust, flip

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, i):
        import torch
        from torchvision.transforms.functional import to_tensor
        key = self.keys[i]
        img = ld.load_variant(key, self.max_side, self.adjust)
        W, H = img.size
        b = torch.tensor(self.boxes[key], dtype=torch.float32) * torch.tensor([W, H, W, H], dtype=torch.float32)
        x = to_tensor(img)
        if self.flip and torch.rand(1).item() < 0.5:
            x = x.flip(-1)
            b = torch.stack([W - b[:, 2], b[:, 1], W - b[:, 0], b[:, 3]], dim=1)
        return x, {"boxes": b, "labels": torch.ones(len(b), dtype=torch.int64)}


def _collate(batch):
    return tuple(zip(*batch))


def train(train_keys, boxes, epochs=12, batch_size=4, lr=0.01, max_side=ld.MAX_SIDE, adjust="none",
          weights=WEIGHTS, recompute=False, log_every=20):
    # Fine-tune on the hand boxes and save the weights, plus a small .json record of the run (time, loss).
    # Skipped if the weights file exists.
    import torch
    weights = Path(weights)
    if weights.exists() and not recompute:
        print(f"detector: {weights.name} exists, not retrained (recompute=True to redo)")
        return weights
    prepare_variants(train_keys, max_side, adjust)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    loader = torch.utils.data.DataLoader(BoxDataset(train_keys, boxes, max_side, adjust), batch_size=batch_size,
                                         shuffle=True, num_workers=4, collate_fn=_collate)
    model = build_model().to(device)
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=lr, momentum=0.9, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=max(1, epochs * 2 // 3), gamma=0.1)
    print(f"detector: training on {len(train_keys)} photos, {epochs} epochs x {len(loader)} batches of {batch_size}, "
          f"lr {lr}, {device}", flush=True)
    start = time.time()
    model.train()
    for epoch in range(1, epochs + 1):
        t0, total = time.time(), 0.0
        for step, (images, targets) in enumerate(loader, start=1):
            images = [x.to(device) for x in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            loss = sum(model(images, targets).values())     # the model returns its four losses in train mode
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
            if step % log_every == 0:
                print(f"    epoch {epoch}/{epochs}  batch {step}/{len(loader)}  loss {total / step:.3f}  "
                      f"({time.time() - t0:.0f} s)", flush=True)
        sched.step()
        left = (time.time() - start) / epoch * (epochs - epoch)
        print(f"  epoch {epoch}/{epochs} done: mean loss {total / len(loader):.3f}, {time.time() - t0:.0f} s, "
              f"about {left / 60:.1f} min left", flush=True)
    weights.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), weights)
    minutes = (time.time() - start) / 60
    record = {"photos": len(train_keys), "epochs": epochs, "batch_size": batch_size, "lr": lr, "device": device,
              "minutes": round(minutes, 2), "final_mean_loss": round(total / len(loader), 4)}
    weights.with_suffix(".json").write_text(json.dumps(record, indent=1))
    print(f"detector: saved {weights}  (total {minutes:.1f} min; record in {weights.with_suffix('.json').name})")
    return weights


def frcnn_predictor(weights=WEIGHTS, max_boxes=20):
    # -> predict(img) -> [prediction, ...], best first
    import torch
    from torchvision.transforms.functional import to_tensor
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(pretrained=False)
    model.load_state_dict(torch.load(weights, map_location=device))
    model.eval().to(device)

    def predict(img):
        W, H = img.size
        with torch.inference_mode():
            out = model([to_tensor(img).to(device)])[0]
        return [[float(s), x1 / W, y1 / H, x2 / W, y2 / H]
                for s, (x1, y1, x2, y2) in zip(out["scores"].tolist()[:max_boxes], out["boxes"].tolist())]
    return predict


def frcnn_predictions(keys, weights=WEIGHTS, max_side=ld.MAX_SIDE, adjust="none", recompute=False):
    # {key: [prediction, ...]}, cached. The model is loaded only if some photo is missing from the cache.
    cache = lc.JsonCache("boxes", f"{Path(weights).stem}__{ld.variant_tag(max_side, adjust)}")
    keys = list(keys)
    todo = len(keys) if recompute else sum(k not in cache.store for k in keys)
    print(f"detector: {len(keys)} photos, {len(keys) - todo} cached, {todo} to predict", flush=True)
    state = {"done": 0, "t0": time.time()}

    def compute(key):
        if "predict" not in state:
            prepare_variants(keys, max_side, adjust)
            print(f"detector: loading {Path(weights).name}", flush=True)
            state["predict"] = frcnn_predictor(weights)
        out = state["predict"](ld.load_variant(key, max_side, adjust))
        state["done"] += 1
        if state["done"] % 50 == 0 or state["done"] == todo:
            print(f"    {state['done']}/{todo} predicted ({time.time() - state['t0']:.0f} s)", flush=True)
        return out

    return dict(zip(keys, cache.get(keys, compute, recompute)))


# ----- Option 2: GinJinn2 (runs in a terminal, in its own conda environment) -----

SPLIT_DIR = lg.GJ_DIR / "dataset_split"     # train/ val/ test/, each with images/ + annotations.json
PREDICT_DIR = lg.GJ_DIR / "all_images"      # photos GinJinn2 will box
PREDICTIONS_DIR = lg.GJ_DIR / "predictions"


def write_ginjinn_split(train_keys, test_keys, boxes, val_frac=0.1, seed=66, max_side=ld.MAX_SIDE, adjust="none"):
    # The split GinJinn2 would otherwise make itself (interactively, at random). Ours keeps the held-out day
    # as test; val is a random tenth of the training photos, used only to watch training.
    rng = np.random.default_rng(seed)
    val = set(rng.choice(train_keys, max(1, round(len(train_keys) * val_frac)), replace=False).tolist())
    parts = {"train": [k for k in train_keys if k not in val], "val": [k for k in train_keys if k in val],
             "test": list(test_keys)}
    for part, keys in parts.items():
        prepare_variants(keys, max_side, adjust)
        records = lg.stage_images(keys, SPLIT_DIR / part / "images", max_side, adjust)
        annotations = []
        for rec, key in zip(records, keys):
            W, H = rec["width"], rec["height"]
            for x1, y1, x2, y2 in boxes[key]:
                w, h = (x2 - x1) * W, (y2 - y1) * H
                annotations.append({"id": len(annotations) + 1, "image_id": rec["id"], "category_id": 1,
                                    "bbox": [x1 * W, y1 * H, w, h], "area": w * h, "iscrowd": 0, "segmentation": []})
        lg.write_coco(records, annotations, SPLIT_DIR / part)
        print(f"ginjinn {part}: {len(records)} images, {len(annotations)} boxes -> {SPLIT_DIR / part}")


def stage_for_prediction(keys, max_side=ld.MAX_SIDE, adjust="none"):
    prepare_variants(keys, max_side, adjust)
    records = lg.stage_images(keys, PREDICT_DIR, max_side, adjust)
    print(f"ginjinn to box: {len(records)} images -> {PREDICT_DIR}")


def stage_ginjinn(max_side=ld.MAX_SIDE, adjust="none"):
    # Everything GinJinn2 needs on disk, with the same split 09_auto_boxes uses. Files already there are kept.
    boxes = load_hand_boxes()
    train_keys, test_keys = split_by_day(list(boxes))
    cat = ld.catalogue(sets=ld.DEFAULT_SETS)
    single_keys = [k for k in cat.path if k.startswith(ld.FULL_SET + "/")]
    write_ginjinn_split(train_keys, test_keys, boxes, max_side=max_side, adjust=adjust)
    stage_for_prediction(test_keys + single_keys, max_side, adjust)


def find_ginjinn_predictions(folder=PREDICTIONS_DIR):
    # The COCO file `ginjinn predict` wrote: the .json in its output folder that is not the cropped one
    found = sorted(p for p in Path(folder).glob("*.json") if "cropped" not in p.name)
    return found[0] if found else None


def ginjinn_predictions(path, keys, image_dir=PREDICT_DIR):
    # GinJinn2's COCO prediction file -> {key: [prediction, ...]}. Images are matched by staged file name.
    coco = json.loads(Path(path).read_text())
    info = {im["id"]: im for im in coco["images"]}
    sizes, by_name, scored = {}, {}, 0
    for a in coco["annotations"]:
        im = info[a["image_id"]]
        name = Path(im["file_name"]).name
        if name not in sizes:       # the file should carry the size; if not, read it from the staged photo
            sizes[name] = (im["width"], im["height"]) if "width" in im else Image.open(Path(image_dir) / name).size
        W, H = sizes[name]
        x, y, w, h = a["bbox"]
        scored += "score" in a
        by_name.setdefault(name, []).append([float(a.get("score", 1.0)), x / W, y / H, (x + w) / W, (y + h) / H])
    out = {k: sorted(by_name.get(lg.staged_name(k), []), reverse=True) for k in keys}
    print(f"ginjinn predictions: {sum(len(v) for v in out.values())} boxes on "
          f"{sum(bool(v) for v in out.values())} of {len(out)} photos  <- {Path(path).name}")
    if coco["annotations"] and not scored:
        print("    warning: no scores in the file (predict needs -s), so every box counts as score 1.0")
    return out
