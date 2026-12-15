# Dataset side of LEAF: catalogue, train / gallery / query split, pre-processed image variants, augmentation.
#
# Expected layout under data/ (one folder per set, one sub-folder per capture area):
#   labeled/<area>/yyyy_mm_dd_IMG_nnnn[_<member>...].jpg     every labeled photo
#   high_q/ low_q/                                           subsets of labeled, same layout and file names
#   crops/<area>/yyyy_mm_dd_IMG_nnnn-bK_<member>.jpg         box K of a mixed photo, cut out by util/make_crops.py
#
#   <area>    where the photo was taken: in_east, in_west, out_east, out_north, out_south, out_west.
#             The in_ / out_ prefix gives the indoor / outdoor groups.
#   <member>  the class. One tag per member in frame, joined by "_"; no tag contains "_".
#             Only images with exactly ONE member are catalogued. Unlabeled (no tag) and mixed (2+) are skipped.
# Images are referred to everywhere by their path relative to data/, e.g. "labeled/out_west/2026_10_22_IMG_1470_rose.jpg".
import re
import zlib
from datetime import date
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageOps

import leaf_cache as lc

FULL_SET = "labeled"
DEFAULT_SETS = (FULL_SET,)      # sets a catalogue is built from; ("labeled", "crops") adds the hand-box crops
GROUPS = ["high_q", "low_q"]                             # subsets given as folders next to labeled/
AREA_GROUPS = {"indoor": "in_", "outdoor": "out_"}       # group -> prefix of the area folder a photo is filed in
EXTS = {".jpg", ".jpeg", ".png"}

SPLIT_FRACS = (0.6, 0.2)    # share of a class's days for train, then gallery; the rest is query

# No summer / fall group: every photo is from the fall (2026-10-22 to 2026-11-20), so there is nothing to compare.
ALL_GROUPS = GROUPS + list(AREA_GROUPS)

NEGATIVE_CLASS = "negative"         # tag for images with no member: never enrolled, always "unknown"
JPEG_QUALITY = 90
MAX_SIDE = 1024             # default longest side of the cached variants. None = full resolution: nothing is
                            # shrunk until a model resizes to its own input. Set a number to compare sizes.
NAME_RE = re.compile(r"^(\d{4})_(\d{2})_(\d{2})_(.+)$")
TAGS_RE = re.compile(r"^IMG_\d+(?:-b\d+)?(?:_(.+))?$")      # -bK marks a crop
PHOTO_RE = re.compile(r"^\d{4}_\d{2}_\d{2}_IMG_\d+")


# ----- Catalogue -----

def parse_name(path):
    # yyyy_mm_dd_IMG_nnnn[_<member>...].ext -> (capture date, the part after the date)
    m = NAME_RE.match(Path(path).stem)
    if m is None:
        raise ValueError(f"unexpected file name: {path}")
    y, mo, d, rest = m.groups()
    return date(int(y), int(mo), int(d)), rest


def photo_id(fname):
    # The photo a file came from: "2026_11_20_IMG_2790-b1_kale.jpg" -> "2026_11_20_IMG_2790"
    return PHOTO_RE.match(fname).group(0)


def parse_members(rest):
    # "IMG_1470_rose" -> ["rose"]    "IMG_1529_chcherry_pwinkle" -> ["chcherry", "pwinkle"]    "IMG_1500" -> []
    # "IMG_2790-b1_kale" -> ["kale"]
    m = TAGS_RE.match(rest)
    if m is None:
        raise ValueError(f"unexpected file name (want IMG_nnnn[_member...]): {rest}")
    return m.group(1).split("_") if m.group(1) else []


def scan(set_dir):
    # One row per single-member image under set_dir/<area>/. The class is the member tag in the file name,
    # the area is the folder. Unlabeled and mixed images are counted and left out.
    rows, mixed, unlabeled = [], 0, 0
    for p in sorted(Path(set_dir).glob("*/*")):
        if p.suffix.lower() not in EXTS:
            continue
        day, rest = parse_name(p)
        members = parse_members(rest)
        if len(members) != 1:
            mixed += len(members) > 1
            unlabeled += len(members) == 0
            continue
        rows.append({"path": str(p.relative_to(lc.DATA_DIR)), "cls": members[0], "date": day, "fname": p.name,
                     "area": p.parent.name})
    if rows or mixed or unlabeled:
        print(f"{Path(set_dir).name}/: {len(rows)} single-member images catalogued; "
              f"skipped {mixed} mixed (2+ members), {unlabeled} unlabeled")
    return pd.DataFrame(rows, columns=["path", "cls", "date", "fname", "area"])


def day_cuts(n, fracs=SPLIT_FRACS):
    # n capture days -> (train_end, gallery_end): days before train_end train, up to gallery_end enrol, the rest query.
    # A class is only useful if it is enrolled, so the gallery is filled first:
    #   n >= 3   every part gets at least one day
    #   n == 2   gallery + query, no train
    #   n == 1   gallery only (enrolled, never queried)
    if n < 3:
        return 0, 1
    train_end = min(max(1, int(n * fracs[0] + 1e-9)), n - 2)
    gallery_end = min(max(train_end + 1, int(n * (fracs[0] + fracs[1]) + 1e-9)), n - 1)
    return train_end, gallery_end


def split_by_date(cat, fracs=SPLIT_FRACS, held_out=()):
    # Per class: earliest days -> train, middle -> gallery, latest -> query. A whole day stays together,
    # so near-duplicate photos never land on both sides. held_out classes (and NEGATIVE_CLASS) become
    # open-set "unknown".
    held_out = set(held_out) | {NEGATIVE_CLASS}
    split = pd.Series("", index=cat.index, dtype=object)
    for cls, rows in cat.groupby("cls"):
        if cls in held_out:
            split[rows.index] = "unknown"
            continue
        days = sorted(rows.date.unique())
        if len(days) < 3:
            print(f"note: {cls} has {len(days)} capture day(s): "
                  + ("gallery + query, no train" if len(days) == 2 else "gallery only, never queried"))
        train_end, gallery_end = day_cuts(len(days), fracs)
        day_split = {day: "train" if i < train_end else "gallery" if i < gallery_end else "query"
                     for i, day in enumerate(days)}
        split[rows.index] = rows.date.map(day_split)
    return split


FOLD_UNITS = ("day", "image")   # what a fold is dealt out of: whole capture days, or single images


def kfold_splits(cat, k=5, seed=66, by="day"):
    # Model selection (report: k-fold over the whole dataset). -> k split columns, one per fold.
    # Each class's units are dealt at random into k folds; in fold f those units are "query" and every
    # other image of the class is "gallery". Two protocols, chosen by what a unit is:
    #
    #   by="day"     a unit is a capture day ("cross-day"). A whole day stays in one fold, so a query is never
    #                matched against a photo from its own day: no near-duplicate from the same burst, light
    #                and background in the gallery. Answers: can it find the plant on a day it has not seen?
    #   by="image"   a unit is one photo ("mixed-day"); crops of the same photo stay together.
    #                Days are mixed, so the gallery usually holds same-day
    #                shots of the query. Answers: can it find the plant under conditions it has seen?
    #                Expect higher numbers; the gap to by="day" is how much of a match is day-specific.
    #
    # There is no "train" part: use this for extractors scored as they are, not for a head trained on the
    # fixed split (its train days would become queries; with by="image" its train images' twins would too).
    #   - a class with one unit (one day / one image) is always gallery; "unknown" rows stay unknown in every fold
    #   - a class with fewer than k units is simply not queried in some folds
    #   - the same seed gives the same folds on every machine, but day folds and image folds are unrelated
    if by not in FOLD_UNITS:
        raise ValueError(f"by must be one of {FOLD_UNITS}, got {by!r}")
    rng = np.random.default_rng(seed)
    fold = pd.Series(-1, index=cat.index)
    for cls, rows in cat[cat.split != "unknown"].groupby("cls"):
        if by == "day":
            unit_idx, units = pd.factorize(rows.date, sort=True)
            n_units = len(units)
        else:
            unit_idx, units = pd.factorize(rows.fname.map(photo_id))    # in row order: whole photos fold as before
            n_units = len(units)
        if n_units < 2:
            continue
        # random fold per unit, starting at a random fold so small classes do not all pile into fold 0
        unit_fold = (rng.permutation(n_units) + int(rng.integers(k))) % k
        fold[rows.index] = unit_fold[unit_idx]
    unknown = (cat.split == "unknown").to_numpy()
    splits = []
    for fold_number in range(k):
        fold_split = np.where(fold.to_numpy() == fold_number, "query", "gallery").astype(object)
        fold_split[unknown] = "unknown"
        splits.append(pd.Series(fold_split, index=cat.index))
    return splits


def enrol_held_out(cat):
    # The "add a member later" case: each held-out class (not the negatives) is enrolled from the
    # earlier half of its capture days and queried with the rest. Returns a copy of the catalogue.
    cat = cat.copy()
    new = cat[(cat.split == "unknown") & (cat.cls != NEGATIVE_CLASS)]
    for cls, rows in new.groupby("cls"):
        day_idx, days = pd.factorize(rows.date, sort=True)
        n_gallery = max(1, len(days) // 2)
        cat.loc[rows.index, "split"] = np.where(day_idx < n_gallery, "gallery", "query")
    return cat


def build_catalogue(fracs=SPLIT_FRACS, held_out=(), sets=DEFAULT_SETS):
    # One row per image of every set in sets; the "set" column says which one it came from
    for set_name in sets:
        if not (lc.DATA_DIR / set_name).is_dir():
            print(f"warning: no {set_name}/ under {lc.DATA_DIR}")
    cat = pd.concat([scan(lc.DATA_DIR / set_name).assign(set=set_name) for set_name in sets], ignore_index=True)

    # Quality groups: a photo belongs to high_q / low_q if the same file also sits in that folder
    image_ids = list(zip(cat.cls, cat.fname))
    for group in GROUPS:
        subset = scan(lc.DATA_DIR / group)
        in_group = set(zip(subset.cls, subset.fname))
        cat[group] = [image_id in in_group for image_id in image_ids]
        if in_group - set(image_ids):
            print(f"warning: {len(in_group - set(image_ids))} images in {group}/ are missing from {FULL_SET}/")

    # Area groups: indoor / outdoor, from the area folder's prefix
    for group, prefix in AREA_GROUPS.items():
        cat[group] = [area.startswith(prefix) for area in cat.area]
    in_no_area = ~cat[list(AREA_GROUPS)].any(axis=1)
    if in_no_area.any():
        print(f"warning: {int(in_no_area.sum())} images are in a folder not named in_... / out_..., "
              "so they are neither indoor nor outdoor")
    cat["split"] = split_by_date(cat, fracs, held_out)
    return cat


def catalogue(rebuild=False, sets=DEFAULT_SETS, **split_kwargs):
    # Cached so every notebook sees the same split: data/cache/catalogue.csv for the default sets,
    # catalogue_labeled+crops.csv and so on for others.
    # rebuild=True after adding images or changing the split settings (01_preprocessing does this).
    sets = tuple(sets)
    path = lc.CACHE_DIR / ("catalogue.csv" if sets == DEFAULT_SETS else f"catalogue_{'+'.join(sets)}.csv")
    if path.exists() and not rebuild:
        return pd.read_csv(path, parse_dates=["date"]).fillna({"area": ""})
    cat = build_catalogue(sets=sets, **split_kwargs)
    path.parent.mkdir(parents=True, exist_ok=True)
    cat.to_csv(path, index=False)
    return cat


# ----- Image variants (cached on disk, steps spelled out in the folder name) -----

ADJUSTMENTS = {
    "none": lambda img: img,
    "autocontrast": lambda img: ImageOps.autocontrast(img, cutoff=1),
    "equalize": ImageOps.equalize,
    "gray": lambda img: ImageOps.grayscale(img).convert("RGB"),   # keep 3 channels for the models
}


def load_image(path):
    return ImageOps.exif_transpose(Image.open(path)).convert("RGB")   # phone photos store rotation in EXIF


def variant_tag(max_side=MAX_SIDE, adjust="none"):
    return lc.tag(m=max_side or "full", adj=adjust)


def variant_path(rel_path, max_side=MAX_SIDE, adjust="none"):
    return lc.DATA_DIR / "processed" / variant_tag(max_side, adjust) / Path(rel_path).with_suffix(".jpg")


def load_variant(rel_path, max_side=MAX_SIDE, adjust="none"):
    # Rotation applied, longest side capped at max_side (None = not capped), adjustment applied. Written once to
    # data/processed/<tag>/<rel_path>; later calls just open that file (much faster than a 12 MP original).
    out = variant_path(rel_path, max_side, adjust)
    if out.exists():
        return Image.open(out).convert("RGB")
    img = load_image(lc.DATA_DIR / rel_path)
    if max_side and max(img.size) > max_side:
        img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    img = ADJUSTMENTS[adjust](img)
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out, quality=JPEG_QUALITY)
    return img


def jpeg_kb(img, quality=JPEG_QUALITY):
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return buf.tell() / 1024


# ----- Augmentation (training images only) -----

MAX_ROT = 15       # degrees, either direction
MIN_CROP = 0.7     # smallest crop, as a fraction of each side
JITTER = 0.2       # contrast / brightness factor drawn from 1 +/- JITTER


def augment(img, rng):
    # Flip, small rotation (leaves black corners), random crop back to the same size, contrast / brightness jitter
    w, h = img.size
    if rng.random() < 0.5:
        img = ImageOps.mirror(img)
    img = img.rotate(rng.uniform(-MAX_ROT, MAX_ROT), resample=Image.Resampling.BILINEAR)
    scale = rng.uniform(MIN_CROP, 1.0)
    crop_w, crop_h = int(w * scale), int(h * scale)
    left = int(rng.integers(0, w - crop_w + 1))
    top = int(rng.integers(0, h - crop_h + 1))
    img = img.crop((left, top, left + crop_w, top + crop_h)).resize((w, h), Image.Resampling.BILINEAR)
    img = ImageEnhance.Contrast(img).enhance(rng.uniform(1 - JITTER, 1 + JITTER))
    img = ImageEnhance.Brightness(img).enhance(rng.uniform(1 - JITTER, 1 + JITTER))
    return img


def augmented_rel_path(rel_path, k, max_side=MAX_SIDE, adjust="none"):
    # Relative to data/, so it can be used as an image key like any other
    folder = Path("processed") / (variant_tag(max_side, adjust) + "_aug")
    return str(folder / Path(rel_path).with_name(f"{Path(rel_path).stem}_aug{k}.jpg"))


def load_augmented(rel_path, k, max_side=MAX_SIDE, adjust="none", seed=0):
    # Copy k of an image's augmentations, cached on disk. The random draw is seeded from the file name
    # and k, so copy k is the same picture on every machine and every run.
    out = lc.DATA_DIR / augmented_rel_path(rel_path, k, max_side, adjust)
    if out.exists():
        return Image.open(out).convert("RGB")
    rng = np.random.default_rng(zlib.crc32(f"{rel_path}:{k}:{seed}".encode()))
    img = augment(load_variant(rel_path, max_side, adjust), rng)
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out, quality=JPEG_QUALITY)
    return img
