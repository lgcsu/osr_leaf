# Paths + caching for the LEAF notebooks. Everything expensive is keyed by a file name, so a second run
# finds the file and skips the work:
#   weights/                    downloaded and converted models
#   data/processed/<tag>/       pre-processed image variants (the tag spells out the steps)
#   data/cache/                 catalogue, detection boxes, embeddings
# Delete a file (or pass recompute=True) to force that one thing to be redone.
import json
import urllib.request
from pathlib import Path

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent      # this file lives in notebooks/
DATA_DIR = PROJECT_DIR / "data"
WEIGHTS_DIR = PROJECT_DIR / "weights"
CACHE_DIR = DATA_DIR / "cache"
THIRD_PARTY_DIR = PROJECT_DIR / "third_party"             # cloned model repos


def tag(**steps):
    # tag(m="full", adj="none") -> "m-full_adj-none": the steps, readable, usable as a file or folder name
    return "_".join(f"{k}-{v}" for k, v in steps.items())


def cached_file(path, build, recompute=False):
    # build(tmp_path) writes the file; it is renamed into place only if build finishes, so a crash
    # never leaves a half-written file that later looks like a cache hit
    path = Path(path)
    if path.exists() and not recompute:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    build(tmp)
    tmp.replace(path)
    return path


def download(url, dest, recompute=False):
    return cached_file(dest, lambda tmp: urllib.request.urlretrieve(url, tmp), recompute)


class JsonCache:
    # key -> small JSON value (e.g. a detection box), one file per cache name
    def __init__(self, kind, name):
        self.path = CACHE_DIR / kind / f"{name}.json"
        self.store = json.loads(self.path.read_text()) if self.path.exists() else {}

    def get(self, keys, compute, recompute=False):
        missing = [k for k in keys if recompute or k not in self.store]
        for k in missing:
            self.store[k] = compute(k)
        if missing:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.store))
        return [self.store[k] for k in keys]


class EmbeddingCache:
    # key -> vector, one .npz per cache name. Only keys not seen before are computed, so adding
    # images costs only the new ones. A changed image under an unchanged name is NOT noticed.
    def __init__(self, name):
        self.path = CACHE_DIR / "embeddings" / f"{name}.npz"
        self.store = {}
        if self.path.exists():
            saved = np.load(self.path, allow_pickle=False)
            self.store = dict(zip(saved["keys"].tolist(), saved["embs"]))

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        keys = sorted(self.store)
        tmp = self.path.with_name(self.path.name + ".tmp.npz")
        np.savez(tmp, keys=np.array(keys), embs=np.stack([self.store[k] for k in keys]))
        tmp.replace(self.path)

    def get(self, keys, compute, recompute=False, save_every=50):
        missing = [k for k in keys if recompute or k not in self.store]
        if missing:
            print(f"    {self.path.stem}: {len(keys) - len(missing)} cached, {len(missing)} to embed", flush=True)
        for i, k in enumerate(missing, start=1):
            self.store[k] = np.asarray(compute(k), dtype=np.float32)
            if i % save_every == 0:
                self.save()                    # keep progress if a long run dies
            if i % (save_every * 10) == 0 or i == len(missing):
                print(f"    {self.path.stem}: {i}/{len(missing)} embedded", flush=True)
        if missing:
            self.save()
        return np.stack([self.store[k] for k in keys]) if len(keys) else np.zeros((0, 0), np.float32)
