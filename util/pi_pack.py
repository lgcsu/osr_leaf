#!/usr/bin/env python3
"""Pack what the Pi needs to identify plants with one model into data/pi/<model>/. Run on helena.

    model.tflite     the model
    gallery.npz      members, prototypes, and every enrolled embedding
    queries.csv      the test images and their true member
    images/          the test images (pre-processed variants, as the notebooks see them)
    members/         one small photo per enrolled member (shown next to the candidates in the demo)
    bundle.json      preprocessing, counts, and this machine's Rank-1 / Rank-5 on the same queries

The gallery is embedded with the .tflite itself (cached like any other extractor), so the Pi compares
its own embeddings with embeddings from the same model and the same preprocessing.

    venv/bin/python util/pi_pack.py weights/efficientnet_b0.tflite            single-member photos
    venv/bin/python util/pi_pack.py weights/efficientnet_b0.tflite --crops    + hand-box crops (91 members)
    venv/bin/python util/pi_pack.py weights/mobilenet_v3_small.tflite --max-queries 200

Then, from the laptop or helena:   rsync -av --progress data/pi/ <pi>:osr_leaf/data/pi/
On the Pi:                         util/pi_identify.py data/pi/efficientnet_b0
"""
import argparse
import csv
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "notebooks"))

import leaf_cache as lc         # noqa: E402
import leaf_data as ld          # noqa: E402
import leaf_edge as le          # noqa: E402
import leaf_litert as ll        # noqa: E402
import leaf_pipeline as lp      # noqa: E402

# Pixel preprocessing per model family: the first prefix that matches the .tflite's name wins.
# Values copied from leaf_keras (rescaling is inside the model), leaf_clip and leaf_plantnet.
CLIP = {"scale": 255.0, "mean": (0.48145466, 0.4578275, 0.40821073), "std": (0.26862954, 0.26130258, 0.27577711)}
PREPROCESS = [
    ("efficientnet", {"scale": 1.0, "mean": None, "std": None}),
    ("mobilenet", {"scale": 1.0, "mean": None, "std": None}),
    ("bioclip", CLIP),
    ("clip", CLIP),
    ("plantnet", {"scale": 255.0, "mean": (0.4425, 0.4695, 0.3266), "std": (0.2353, 0.2219, 0.2325)}),
]


THUMB_SIDE = 320       # longest side of a member's reference photo in the bundle


def preprocess_for(name):
    for prefix, settings in PREPROCESS:
        if name.startswith(prefix):
            return settings
    raise SystemExit(f"no preprocessing known for {name!r}: add its prefix to PREPROCESS in {Path(__file__).name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("model", type=Path, help="the .tflite to pack")
    parser.add_argument("--crops", action="store_true", help="use the catalogue with the hand-box crops")
    parser.add_argument("--enrol", nargs="+", default=["train", "gallery"],
                        help="splits whose images are enrolled (default: train gallery)")
    parser.add_argument("--max-queries", type=int, help="pack a random sample of this many test images")
    parser.add_argument("--seed", type=int, default=66)
    parser.add_argument("--name", help="bundle and embedding-cache name (default: the model's file name)")
    args = parser.parse_args()

    name = args.name or args.model.stem
    prep = preprocess_for(name)
    sets = ("labeled", "crops") if args.crops else ld.DEFAULT_SETS
    out = lc.DATA_DIR / "pi" / (name + ("+crops" if args.crops else ""))
    print(f"[1/6] model {args.model} ({args.model.stat().st_size / 1e6:.1f} MB), preprocessing {prep}")
    print(f"      bundle -> {out}")

    cat = ld.catalogue(sets=sets)
    is_enrolled = cat.split.isin(args.enrol).to_numpy()
    is_query = (cat.split == "query").to_numpy()
    print(f"[2/6] catalogue {'+'.join(sets)}: {len(cat)} images, {cat.cls.nunique()} members; "
          f"{is_enrolled.sum()} enrolled ({' + '.join(args.enrol)}), {is_query.sum()} queries")

    print(f"[3/6] embeddings from the .tflite (cache name {name!r})")
    extractor = lp.Lazy(lambda: ll.LiteRTExtractor(args.model, **prep))
    embs = lp.embed_keys(cat.path, name, extractor)
    print(f"      {embs.shape[0]} embeddings of length {embs.shape[1]}")

    classes, protos = lp.prototypes(embs[is_enrolled], cat.cls[is_enrolled])
    gallery = le.Gallery(classes, protos, embs[is_enrolled], cat.cls[is_enrolled])
    print(f"[4/6] gallery: {len(classes)} members, {is_enrolled.sum()} embeddings")

    queries = cat[is_query]
    if args.max_queries and args.max_queries < len(queries):
        queries = queries.sample(args.max_queries, random_state=args.seed).sort_index()
        print(f"      sampled {len(queries)} of {is_query.sum()} queries (seed {args.seed})")
    query_embs = embs[queries.index.to_numpy()]

    reference = {}
    for scoring in le.SCORINGS:
        ranks = [gallery.rank_of(gallery.scores(emb, scoring), member) for emb, member in zip(query_embs, queries.cls)]
        enrolled_ranks = [rank for rank in ranks if rank is not None]
        reference[scoring] = le.summarize_ranks(enrolled_ranks)
        r = reference[scoring]
        if r["queries"]:
            print(f"[5/6] here, {scoring:5s}: Rank-1 {r['rank1']:.3f}  Rank-5 {r['rank5']:.3f}  MRR {r['mrr']:.3f}  "
                  f"({r['queries']} queries, {len(ranks) - len(enrolled_ranks)} with a member that is not enrolled)")
        else:
            print(f"[5/6] here, {scoring:5s}: no query has an enrolled member")

    print(f"[6/6] writing {out}")
    (out / "images").mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.model, out / "model.tflite")
    gallery.save(out / "gallery.npz")
    copied = skipped = 0
    with open(out / "queries.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "cls", "date"])
        for rel_path, member, day in zip(queries.path, queries.cls, queries.date):
            ld.load_variant(rel_path)                               # makes the variant if it is not on disk yet
            source = ld.variant_path(rel_path)
            target = out / "images" / Path(rel_path).with_suffix(".jpg")
            if target.exists() and target.stat().st_size == source.stat().st_size:
                skipped += 1
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
                copied += 1
            writer.writerow([str(target.relative_to(out)), member, day])
    wanted = {out / "images" / Path(p).with_suffix(".jpg") for p in queries.path}
    stale = [p for p in (out / "images").rglob("*.jpg") if p not in wanted]
    for path in stale:
        path.unlink()

    # One small reference photo per member, for the demo's picture of the candidates (gallery split first)
    (out / "members").mkdir(exist_ok=True)
    thumbs_made = thumbs_kept = 0
    for member, group in cat[is_enrolled].groupby("cls"):
        target = out / "members" / f"{member}.jpg"
        if target.exists():
            thumbs_kept += 1
            continue
        from_gallery = group[group.split == "gallery"]
        image = ld.load_variant((from_gallery if len(from_gallery) else group).path.iloc[0])
        image.thumbnail((THUMB_SIDE, THUMB_SIDE))
        image.save(target, quality=85)
        thumbs_made += 1
    print(f"      member photos for the demo: {thumbs_made} written, {thumbs_kept} already there (members/, {THUMB_SIDE} px)")
    (out / "bundle.json").write_text(json.dumps({
        "name": out.name, "model": args.model.name, "model_mb": args.model.stat().st_size / 1e6,
        "preprocess": prep, "catalogue": "+".join(sets), "variant": ld.variant_tag(),
        "enrolled_splits": args.enrol, "members": len(classes), "enrolled_images": int(is_enrolled.sum()),
        "queries": len(queries), "embedding_length": int(embs.shape[1]),
        "reference": reference, "packed": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }, indent=2))

    size_mb = sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) / 1e6
    print(f"\nSummary: {out.name}")
    print(f"  members {len(classes)}, enrolled images {is_enrolled.sum()}, queries {len(queries)}")
    print(f"  images copied {copied}, already there {skipped}, stale removed {len(stale)}")
    print(f"  files: model.tflite, gallery.npz, queries.csv, bundle.json, images/, members/   total {size_mb:.0f} MB")
    print("  next, on the laptop: scripts/fetch_helena.sh (brings data/pi/ back), then scripts/sync.sh (sends it to the Pi)")


if __name__ == "__main__":
    main()
