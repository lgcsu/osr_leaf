# GinJinn2 helpers: stage a subset for annotation, pre-annotate it with another detector, check the
# COCO file, and read GinJinn2's predictions back as boxes. GinJinn2 itself runs in a terminal, in its
# own conda environment (see 06_ginjinn2.ipynb).
import json
from pathlib import Path

import leaf_cache as lc
import leaf_data as ld

GJ_DIR = lc.DATA_DIR / "ginjinn"
DATASET_DIR = GJ_DIR / "dataset"       # images/ + annotations.json, the layout GinJinn2 reads
CATEGORY = "plant"


def staged_name(key):
    return Path(key).stem + ".jpg"


def pick_subset(cat, per_class=8, seed=66):
    # per_class images per class, from train + gallery only, so query images never train the detector
    pool = cat[cat.split.isin(["train", "gallery"])]
    return (pool.groupby("cls", group_keys=False)
                .apply(lambda rows: rows.sample(min(per_class, len(rows)), random_state=seed)))


def stage_images(keys, out_dir, max_side=ld.MAX_SIDE, adjust="none"):
    # Copy the cached variants flat into out_dir (GinJinn2 wants one folder; our file names are unique).
    # Variants already have the EXIF rotation baked in, which avoids the CVAT / GinJinn2 orientation mismatch,
    # and using the same variant keeps GinJinn2's boxes in the coordinates the croppers expect.
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for i, key in enumerate(keys, start=1):
        img = ld.load_variant(key, max_side, adjust)
        dest = out_dir / staged_name(key)
        if not dest.exists():
            img.save(dest, quality=95)
        records.append({"id": i, "file_name": dest.name, "width": img.width, "height": img.height})
    return records


def propose_annotations(records, keys, boxes):
    # boxes: {image key: [x1, y1, x2, y2] or None} from another detector.
    # COCO boxes are [x, y, width, height]. Returns (annotations, file names that still need a box by hand).
    annotations, empty = [], []
    for rec, key in zip(records, keys):
        box = boxes.get(key)
        if box is None:
            empty.append(rec["file_name"])
            continue
        x1, y1, x2, y2 = box
        annotations.append({
            "id": len(annotations) + 1, "image_id": rec["id"], "category_id": 1,
            "bbox": [x1, y1, x2 - x1, y2 - y1], "area": (x2 - x1) * (y2 - y1),
            "iscrowd": 0, "segmentation": [],
        })
    return annotations, empty


def write_coco(records, annotations, dataset_dir=DATASET_DIR):
    coco = {"images": records, "annotations": annotations, "categories": [{"id": 1, "name": CATEGORY}]}
    (Path(dataset_dir) / "annotations.json").write_text(json.dumps(coco))


def check_dataset(dataset_dir=DATASET_DIR):
    # Run after exporting from the annotation tool, before training
    dataset_dir = Path(dataset_dir)
    coco = json.loads((dataset_dir / "annotations.json").read_text())
    on_disk = {p.name for p in (dataset_dir / "images").iterdir()}
    listed = {im["file_name"] for im in coco["images"]}
    boxed = {a["image_id"] for a in coco["annotations"]}
    sizes = {im["id"]: (im["width"], im["height"]) for im in coco["images"]}
    bad = [a["id"] for a in coco["annotations"]
           if a["bbox"][0] < 0 or a["bbox"][1] < 0
           or a["bbox"][0] + a["bbox"][2] > sizes[a["image_id"]][0] + 1
           or a["bbox"][1] + a["bbox"][3] > sizes[a["image_id"]][1] + 1]
    return {
        "images_listed": len(listed), "images_on_disk": len(on_disk),
        "listed_but_missing": sorted(listed - on_disk)[:5],
        "images_without_box": sum(im["id"] not in boxed for im in coco["images"]),
        "categories": [c["name"] for c in coco["categories"]],
        "boxes_outside_image": len(bad),
    }


def predicted_boxes(path, keys):
    # GinJinn2's COCO prediction file -> {image key: best [x1, y1, x2, y2] or None}, ready for
    # leaf_pipeline.box_cropper. Matches predictions to keys by staged file name.
    coco = json.loads(Path(path).read_text())
    names = {im["id"]: im["file_name"] for im in coco["images"]}
    best = {}
    for a in coco["annotations"]:
        name, score = names[a["image_id"]], a.get("score", 1.0)
        if name not in best or score > best[name][0]:
            x, y, w, h = a["bbox"]
            best[name] = (score, [x, y, x + w, y + h])
    return {k: (best[staged_name(k)][1] if staged_name(k) in best else None) for k in keys}
