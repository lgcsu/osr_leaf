"""LEAF in one module: photo -> embedding -> closest enrolled members.

    scan()          photo folder -> catalogue (member and day come from the file name)
    split_by_day()  each member's days -> train / gallery / query
    prepared()      photo -> rotated, 1024 px copy (cached)
    Extractor       .tflite model: image -> unit-length embedding
    embed_all()     catalogue -> embeddings (cached)
    Gallery         enrolled embeddings -> one score per member (proto, nn, proto+nn)
    rank_table()    accuracy of every rule x 1 / 2 / 3 photos per identification

Needs numpy, pillow and ai-edge-litert only, so the same file runs on the desktop and on the Pi.
"""
import os
import re
import time
from pathlib import Path
from typing import NamedTuple

import numpy as np
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
OUT = Path(os.environ.get("LEAF_OUT", HERE / "out"))    # everything this example writes
WEIGHTS, CACHE, BUNDLES, RESULTS = OUT / "weights", OUT / "cache", OUT / "bundles", OUT / "results"

MAX_SIDE = 1024         # longest side of the cached photo copies
INPUT_SIZE = 224        # every model here takes 224 x 224
SEED = 66
RULES = ("proto", "nn", "proto+nn")


def default_photos():
    # LEAF_PHOTOS if set, else the project's photo folder (two layouts are in use)
    if os.environ.get("LEAF_PHOTOS"):
        return Path(os.environ["LEAF_PHOTOS"])
    for folder in (HERE.parent / "data" / "labeled", HERE.parent / "img_processing" / "full"):
        if folder.is_dir():
            return Path(os.path.relpath(folder))    # relative: no home directory in printed or saved paths
    raise SystemExit("no photo folder found: set LEAF_PHOTOS or pass --photos")


# ----- 1. Catalogue: file names carry the labels -----

# <area>/yyyy_mm_dd_IMG_nnnn[-bK][_member...].jpg     -bK marks box K of a mixed photo (a crop)
NAME = re.compile(r"^(\d{4})_(\d{2})_(\d{2})_IMG_\d+(?:-b\d+)?(?:_(.+))?$")


class Photo(NamedTuple):
    path: Path      # the original file
    key: str        # "<area>/<file stem>": its name in caches and bundles
    member: str     # the plant, e.g. "aspen5"
    day: str        # capture day, "2026-11-20"
    area: str       # "in_east", "out_west", ...
    split: str = ""


def scan(photos=None, verbose=True):
    # One Photo per image with exactly one member tag. Mixed (2+ tags) and unlabeled photos are left out.
    photos = Path(photos or default_photos())
    found, mixed, unlabeled, odd = [], 0, 0, 0
    for path in sorted(photos.glob("*/*")):
        if path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        match = NAME.match(path.stem)
        if match is None:
            odd += 1
            continue
        year, month, day, tags = match.groups()
        members = tags.split("_") if tags else []
        if len(members) != 1:
            mixed += len(members) > 1
            unlabeled += len(members) == 0
            continue
        found.append(Photo(path, f"{path.parent.name}/{path.stem}", members[0], f"{year}-{month}-{day}", path.parent.name))
    if verbose:
        print(f"scan {photos}: {len(found)} single-member photos of {len({p.member for p in found})} members; "
              f"skipped {mixed} mixed, {unlabeled} unlabeled, {odd} with an unexpected name")
    return found


def day_cuts(n, fracs=(0.6, 0.2)):
    # n capture days -> (train_end, gallery_end). The gallery is filled first: a member must be enrolled to count.
    #   n >= 3: every part gets a day    n == 2: gallery + query    n == 1: gallery only
    if n < 3:
        return 0, 1
    train_end = min(max(1, int(n * fracs[0] + 1e-9)), n - 2)
    gallery_end = min(max(train_end + 1, int(n * (fracs[0] + fracs[1]) + 1e-9)), n - 1)
    return train_end, gallery_end


def split_by_day(photos, fracs=(0.6, 0.2)):
    # Per member: earliest days -> train, middle -> gallery, latest -> query.
    # A whole day stays on one side, so near-duplicate shots never sit on both.
    days_of = {}
    for photo in photos:
        days_of.setdefault(photo.member, set()).add(photo.day)
    part = {}
    for member, days in days_of.items():
        train_end, gallery_end = day_cuts(len(days), fracs)
        for i, day in enumerate(sorted(days)):
            part[member, day] = "train" if i < train_end else "gallery" if i < gallery_end else "query"
    return [photo._replace(split=part[photo.member, photo.day]) for photo in photos]


def catalogue(photos=None, verbose=True):
    cat = split_by_day(scan(photos, verbose))
    if verbose:
        counts = {split: sum(p.split == split for p in cat) for split in ("train", "gallery", "query")}
        print(f"split by day: {counts}")
    return cat


# ----- 2. Photo copies -----

def prepared(photo, max_side=MAX_SIDE):
    # Phone rotation applied, longest side capped, saved once as JPEG. Always read back from disk,
    # so the desktop and the Pi see the same pixels.
    copy = CACHE / f"photos-{max_side}" / f"{photo.key}.jpg"
    if not copy.exists():
        image = ImageOps.exif_transpose(Image.open(photo.path)).convert("RGB")
        image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)     # never enlarges
        copy.parent.mkdir(parents=True, exist_ok=True)
        image.save(copy, quality=90)
    return copy


# ----- 3. Model: image -> embedding -----

# Pixel preprocessing per model family, matched on the start of the .tflite's name.
# The Keras models rescale inside the model, so they take raw 0..255.
CLIP_NORM = {"scale": 255.0, "mean": (0.48145466, 0.4578275, 0.40821073), "std": (0.26862954, 0.26130258, 0.27577711)}
PREPROCESS = {
    "efficientnet": {"scale": 1.0, "mean": None, "std": None},
    "mobilenet": {"scale": 1.0, "mean": None, "std": None},
    "bioclip": CLIP_NORM,
    "plantnet": {"scale": 255.0, "mean": (0.4425, 0.4695, 0.3266), "std": (0.2353, 0.2219, 0.2325)},
}


def preprocess_for(name):
    for family, settings in PREPROCESS.items():
        if name.startswith(family):
            return settings
    raise SystemExit(f"no preprocessing known for {name!r}: add its family to PREPROCESS in leaf.py")


def unit(vector):
    return vector / (np.linalg.norm(vector) + 1e-9)


class Extractor:
    """A .tflite model as  image -> unit-length embedding.

    prepare()  squash to the input size, scale, normalize, reorder channels, quantize if the model wants integers
    run()      one model call on a prepared input
    """

    def __init__(self, path, preprocess=None, threads=4):
        from ai_edge_litert.interpreter import Interpreter, OpResolverType
        self.path = Path(path)
        self.pre = preprocess or preprocess_for(self.path.stem)
        settings = dict(model_path=str(path), num_threads=threads)
        self.xnnpack = True
        try:
            self.interp = Interpreter(**settings)
            self.interp.allocate_tensors()
        except RuntimeError:
            # XNNPACK (the fast CPU path) refuses some quantized graphs: fall back to the built-in kernels
            self.interp = Interpreter(**settings, experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
            self.interp.allocate_tensors()
            self.xnnpack = False
        self.inp = self.interp.get_input_details()[0]
        self.out = self.interp.get_output_details()[0]
        shape = [int(v) for v in self.inp["shape"]]
        self.channels_first = shape[1] == 3                 # PyTorch-converted models: (1, 3, h, w)
        height, width = shape[2:4] if self.channels_first else shape[1:3]
        self.size = (width, height)

    def prepare(self, image):
        x = np.asarray(image.convert("RGB").resize(self.size, Image.Resampling.BICUBIC), np.float32) / self.pre["scale"]
        if self.pre["mean"] is not None:
            x = (x - np.array(self.pre["mean"], np.float32)) / np.array(self.pre["std"], np.float32)
        if self.channels_first:
            x = x.transpose(2, 0, 1)
        x = x[None]
        if self.inp["dtype"] != np.float32:                 # int8 model: stored = x / scale + zero_point
            scale, zero = self.inp["quantization"]
            limits = np.iinfo(self.inp["dtype"])
            x = np.clip(np.round(x / scale + zero), limits.min, limits.max)
        return x.astype(self.inp["dtype"])

    def run(self, x):
        self.interp.set_tensor(self.inp["index"], x)
        self.interp.invoke()
        y = self.interp.get_tensor(self.out["index"]).astype(np.float32)
        scale, zero = self.out["quantization"]
        if scale:                                           # int8 output back to float
            y = (y - zero) * scale
        return unit(y.reshape(-1))

    def __call__(self, image):
        return self.run(self.prepare(image))

    def warm_up(self, runs=3):
        blank = np.zeros(self.inp["shape"], self.inp["dtype"])
        for _ in range(runs):
            self.run(blank)


def embed_all(photos, model, name=None, verbose=True):
    # -> (n, d) array, one row per photo. Cached per model in out/cache/embeddings/<name>.npz, keyed by photo.
    model = Path(model)
    file = CACHE / "embeddings" / f"{name or model.stem}.npz"
    done = dict(np.load(file)) if file.exists() else {}
    todo = [photo for photo in photos if photo.key not in done]
    if todo:
        extractor = Extractor(model)
        started = time.perf_counter()
        for number, photo in enumerate(todo, start=1):
            done[photo.key] = extractor(Image.open(prepared(photo)))
            if verbose and (number % 100 == 0 or number == len(todo)):
                print(f"    {model.name}: embedded {number} of {len(todo)} ({time.perf_counter() - started:.0f} s)")
        file.parent.mkdir(parents=True, exist_ok=True)
        np.savez(file, **done)
    if verbose:
        print(f"embeddings {file.name}: {len(photos)} photos, {len(todo)} new, {len(photos) - len(todo)} from the cache")
    return np.stack([done[photo.key] for photo in photos])


# ----- 4. Gallery: embedding -> one score per member -----

def standardize(scores):
    # z-score over members: puts two rules on one scale before adding them
    scores = np.asarray(scores, float)
    return (scores - scores.mean()) / (scores.std() + 1e-9)


class Gallery:
    """Everything enrolled, for one model.

    members  names, sorted
    protos   one unit-length mean embedding per member     (rule "proto")
    embs     every enrolled embedding; labels = its member (rule "nn")
    """

    def __init__(self, members, protos, embs, labels):
        self.members = [str(m) for m in members]
        self.protos = np.asarray(protos, np.float32)
        self.embs = np.asarray(embs, np.float32)
        self.labels = np.asarray(labels).astype(str)
        column = {member: j for j, member in enumerate(self.members)}
        self.column_of_row = np.array([column[label] for label in self.labels])

    @classmethod
    def enrol(cls, embs, labels):
        embs, labels = np.asarray(embs), np.asarray(labels)
        members = sorted(set(labels))
        protos = np.stack([unit(embs[labels == member].mean(axis=0)) for member in members])
        return cls(members, protos, embs, labels)

    def save(self, path):
        np.savez(path, classes=np.array(self.members), protos=self.protos, embs=self.embs, labels=self.labels)

    @classmethod
    def load(cls, path):
        saved = np.load(path, allow_pickle=False)
        return cls(saved["classes"], saved["protos"], saved["embs"], saved["labels"])

    def scores(self, emb, rule="proto"):
        # Unit vectors, so cosine similarity is a dot product
        if rule == "proto":                     # closeness to each member's average
            return self.protos @ emb
        if rule == "nn":                        # closeness to each member's best single photo
            best = np.full(len(self.members), -np.inf, np.float32)
            np.maximum.at(best, self.column_of_row, self.embs @ emb)
            return best
        if rule == "proto+nn":                  # both, each standardized, added
            return standardize(self.scores(emb, "proto")) + standardize(self.scores(emb, "nn"))
        raise ValueError(f"rule must be one of {RULES}, got {rule!r}")

    def top(self, scores, k=5):
        return [(self.members[j], float(scores[j])) for j in np.argsort(-scores)[:k]]

    def rank_of(self, scores, member):
        # 1 + how many members score strictly higher. None if the member is not enrolled.
        if member not in self.members:
            return None
        return 1 + int((scores > scores[self.members.index(member)]).sum())


# ----- 5. Accuracy -----

def summarize(ranks):
    ranks = np.asarray([rank for rank in ranks if rank is not None], float)
    if len(ranks) == 0:
        return {"queries": 0, "rank1": None, "rank5": None, "mrr": None}
    return {"queries": len(ranks), "rank1": float((ranks == 1).mean()), "rank5": float((ranks <= 5).mean()),
            "mrr": float((1 / ranks).mean())}


def shot_sets(groups, shots, rng):
    # Several photos per identification: each photo plus up to (shots - 1) others of its group, drawn at random.
    # -> one list of rows per photo, the photo itself first
    rows_of = {}
    for row, group in enumerate(groups):
        rows_of.setdefault(group, []).append(row)
    sets = []
    for row, group in enumerate(groups):
        others = [other for other in rows_of[group] if other != row]
        extra = rng.choice(others, size=min(shots - 1, len(others)), replace=False) if shots > 1 and others else []
        sets.append([row, *(int(other) for other in extra)])
    return sets


def rank_table(gallery, embs, truths, groups, shots=(1, 2, 3), photo_ms=None, seed=SEED):
    # Every rule x every number of photos, on the same embeddings. Several photos: their member scores are averaged.
    # groups: photos that may be pooled share a value (same member, same day).
    # photo_ms: measured decode + resize + model time per photo; given, each row also gets the latency of one identification.
    table = []
    for rule in RULES:
        scores, score_ms = [], []
        for emb in embs:
            start = time.perf_counter()
            scores.append(gallery.scores(emb, rule))
            score_ms.append((time.perf_counter() - start) * 1000)
        scores, score_ms = np.asarray(scores, float), np.asarray(score_ms)
        for n in shots:
            sets = shot_sets(groups, n, np.random.default_rng(seed))
            ranks = [gallery.rank_of(scores[rows].mean(axis=0), truth) for rows, truth in zip(sets, truths)]
            row = {"rule": rule, "shots": n, **summarize(ranks), "with_all_shots": sum(len(rows) == n for rows in sets)}
            if photo_ms is not None:
                ms = np.array([np.asarray(photo_ms)[rows].sum() + score_ms[rows].sum() for rows in sets])
                row.update(latency_ms_mean=float(ms.mean()), latency_ms_p95=float(np.percentile(ms, 95)))
            table.append(row)
    return table


def print_rank_table(table, indent="  "):
    timed = "latency_ms_mean" in table[0]
    print(f"{indent}rule      photos  Rank-5  Rank-1    MRR" + ("   mean ms   p95 ms" if timed else ""))
    for row in table:
        if row["queries"]:
            print(f"{indent}{row['rule']:9s} {row['shots']:6d} {row['rank5']:7.3f} {row['rank1']:7.3f} {row['mrr']:6.3f}"
                  + (f" {row['latency_ms_mean']:9.1f} {row['latency_ms_p95']:8.1f}" if timed else ""))
