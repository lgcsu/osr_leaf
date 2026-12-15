#!/usr/bin/env python3
"""Step 2: pack one model and everything the Pi needs to test it into out/bundles/<name>/.

    model.tflite    the model
    gallery.npz     members, prototypes, every enrolled embedding
    queries.csv     the test photos and their true member
    images/         the test photos (the 1024 px copies)
    members/        one small photo per member, for the demo picture
    bundle.json     preprocessing, counts, and this machine's accuracy on the same photos

The gallery is embedded by the .tflite itself, so the Pi compares like with like.

    python 2_pack.py out/weights/mobilenet_v3_small.tflite
    python 2_pack.py ../weights/plantnet_vits-dyn.tflite --photos ../data/labeled
    python 2_pack.py out/weights/efficientnet_b0.tflite --max-queries 20      a small bundle to try things with
"""
import argparse
import csv
import json
import shutil
import time
from pathlib import Path

import numpy as np
from PIL import Image

import leaf


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("model", type=Path, help="the .tflite to pack")
    parser.add_argument("--photos", type=Path, help="photo folder (default: the project's)")
    parser.add_argument("--name", help="bundle name (default: the model's file name)")
    parser.add_argument("--max-queries", type=int, help="pack a random sample of this many test photos")
    args = parser.parse_args()

    name = args.name or args.model.stem
    out = leaf.BUNDLES / name
    pre = leaf.preprocess_for(name)
    print(f"[1/5] model {args.model} ({args.model.stat().st_size / 1e6:.1f} MB) -> bundle {out}")

    cat = leaf.catalogue(args.photos)
    enrolled = [i for i, photo in enumerate(cat) if photo.split in ("train", "gallery")]
    queries = [i for i, photo in enumerate(cat) if photo.split == "query"]
    print(f"[2/5] {len(cat)} photos: {len(enrolled)} enrolled (train + gallery days), {len(queries)} queries (latest days)")
    if args.max_queries and args.max_queries < len(queries):
        queries = sorted(np.random.default_rng(leaf.SEED).choice(queries, args.max_queries, replace=False).tolist())
        print(f"      sampled {len(queries)} queries (seed {leaf.SEED})")

    print("[3/5] embeddings through the .tflite")
    embs = leaf.embed_all(cat, args.model, name)
    gallery = leaf.Gallery.enrol(embs[enrolled], [cat[i].member for i in enrolled])
    print(f"      gallery: {len(gallery.members)} members, {len(enrolled)} embeddings of length {embs.shape[1]}")

    print("[4/5] accuracy here, on the packed queries")
    table = leaf.rank_table(gallery, embs[queries], [cat[i].member for i in queries],
                            [f"{cat[i].member}|{cat[i].day}" for i in queries])
    leaf.print_rank_table(table, indent="      ")
    reference = {row["rule"]: {key: row[key] for key in ("queries", "rank1", "rank5", "mrr")} for row in table if row["shots"] == 1}

    print(f"[5/5] writing {out}")
    for folder in ("images", "members"):                    # rebuilt each time: no stale photos
        shutil.rmtree(out / folder, ignore_errors=True)
        (out / folder).mkdir(parents=True)
    shutil.copy2(args.model, out / "model.tflite")
    gallery.save(out / "gallery.npz")
    with open(out / "queries.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "cls", "date"])
        for i in queries:
            target = out / "images" / f"{cat[i].key}.jpg"
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(leaf.prepared(cat[i]), target)
            writer.writerow([target.relative_to(out), cat[i].member, cat[i].day])
    first_photo = {}                                        # per member: its first gallery-day photo, else its first
    for split in ("gallery", "train"):
        for i in enrolled:
            if cat[i].split == split:
                first_photo.setdefault(cat[i].member, cat[i])
    for member, photo in first_photo.items():
        thumb = Image.open(leaf.prepared(photo))
        thumb.thumbnail((320, 320))
        thumb.save(out / "members" / f"{member}.jpg", quality=85)
    (out / "bundle.json").write_text(json.dumps({
        "name": name, "model": args.model.name, "model_mb": args.model.stat().st_size / 1e6, "preprocess": pre,
        "members": len(gallery.members), "enrolled_images": len(enrolled), "queries": len(queries),
        "embedding_length": int(embs.shape[1]), "reference": reference, "packed": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }, indent=2))

    size_mb = sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) / 1e6
    best = reference["proto+nn"]
    print(f"\nSummary: bundle {name}, {size_mb:.0f} MB")
    print(f"  {len(gallery.members)} members, {len(enrolled)} enrolled photos, {len(queries)} test photos, {len(first_photo)} member photos")
    if best["queries"]:
        print(f"  proto+nn, one photo: Rank-5 {best['rank5']:.3f}, Rank-1 {best['rank1']:.3f}")
    print(f"  next: python 3_identify.py {out}")


if __name__ == "__main__":
    main()
