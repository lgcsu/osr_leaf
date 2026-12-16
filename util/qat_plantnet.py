#!/usr/bin/env python3
"""Quantization-aware training (QAT) test on Pl@ntNet ViT-S: can full int8 be made to work? Run ON helena.

    venv/bin/python util/qat_plantnet.py train      normal environment, GPU: simulate int8, fine-tune, save
    INT8_PRUNED=1 QUANTS=dyn,int8 scripts/helena_convert.sh variants plantnet       conversion environment
    venv/bin/python util/qat_plantnet.py score      normal environment: the .tflite files through LiteRT

train
  1. Loads the train-day images and the float model's embeddings of them (the teacher), as 16_vit_prune_quantize does.
  2. Puts simulated int8 into a copy of the model: weights rounded to 8 bits per output channel, and the output
     of every Linear / Conv2d / LayerNorm / GELU rounded to 8 bits over a measured range.
  3. Scores four models in PyTorch on the fixed split (prototype score, crops catalogue, as in 16):
       float                         the reference
       simulated int8, untrained     what rounding alone costs
       simulated int8, after QAT     what the fine-tune wins back
       QAT weights, rounding off     the float model that gets converted
  4. Saves the QAT weights as weights/vit/plantnet_vits-qat.pt + .json, which util/convert_variants.py converts.

score
  Every weights/plantnet_vits{,-qat}{,-dyn,-int8,-int8mse,-int8fn,-int8msefn,-int16}.tflite that exists: Rank-5, Rank-1, mean cosine to the
  float PyTorch model, file size, model-only ms on this CPU.

Writes results/qat/plantnet_train.csv and results/qat/plantnet_litert.csv.

Reading the result: if "simulated int8, untrained" is already close to float, rounding weights and layer outputs is
not what breaks the real int8 file. The break is then inside an operation the converter splits into small steps
(layer norm, softmax, GELU), and training cannot reach it: those steps would have to stay in float.
The simulation is module-level, so it is an estimate of the converted model, not a copy of it.
"""
import argparse
import csv
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils import parametrize

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "notebooks"))

import leaf_cache as lc         # noqa: E402
import leaf_data as ld          # noqa: E402
import leaf_litert as ll        # noqa: E402
import leaf_pipeline as lp      # noqa: E402
import leaf_vit as lv           # noqa: E402

KEY = "plantnet"
VARIANT = f"{lv.MODELS[KEY]['stem']}-qat"
OUT = ROOT / "results" / "qat"
MAX_SIDE, ADJUST = ld.MAX_SIDE, "none"
SUFFIXES = ("", "-dyn", "-int8", "-int8mse", "-int8fn", "-int8msefn", "-int16")      # util/convert_variants.py makes these


def ste(x, rounded):
    # Straight-through estimator: forward gives `rounded`, backward treats the rounding as the identity
    return x + (rounded - x).detach()


class WeightFakeQuant(torch.nn.Module):
    # 8-bit symmetric, one scale per output channel: scale = max|w| / 127 over that channel
    def __init__(self):
        super().__init__()
        self.on = True

    def forward(self, w):
        if not self.on:
            return w
        scale = w.detach().abs().amax(dim=tuple(range(1, w.ndim)), keepdim=True).clamp_min(1e-8) / 127
        return ste(w, torch.round(w / scale).clamp(-127, 127) * scale)


class ActFakeQuant(torch.nn.Module):
    # 8-bit over [lo, hi], one range per tensor. mode: "off", "observe" (measure the range), "quant"
    def __init__(self, momentum=0.01):
        super().__init__()
        self.mode, self.update, self.momentum = "off", False, momentum
        self.register_buffer("lo", torch.tensor(float("inf")))
        self.register_buffer("hi", torch.tensor(float("-inf")))

    def forward(self, x):
        if self.mode == "off":
            return x
        if self.mode == "observe":                          # plain min / max, like min-max calibration
            self.lo.copy_(torch.minimum(self.lo, x.detach().min()))
            self.hi.copy_(torch.maximum(self.hi, x.detach().max()))
            return x
        if self.update:                                     # during QAT the range follows the moving weights
            self.lo.mul_(1 - self.momentum).add_(self.momentum * x.detach().min())
            self.hi.mul_(1 - self.momentum).add_(self.momentum * x.detach().max())
        lo, hi = self.lo.clamp(max=0.0), self.hi.clamp(min=0.0)      # the range always holds zero, as in LiteRT
        scale = (hi - lo).clamp_min(1e-8) / 255
        clipped = torch.minimum(torch.maximum(x, lo), hi)
        return ste(clipped, torch.round((clipped - lo) / scale) * scale + lo)


class Simulated:
    # A model with simulated int8 attached, and the switches for it
    def __init__(self, model):
        self.model, self.weights, self.acts, self.handles = model, [], [], []
        kinds = {"Linear": 0, "Conv2d": 0, "LayerNorm": 0, "GELU": 0}
        for module in list(model.modules()):
            name = type(module).__name__
            if isinstance(module, (torch.nn.Linear, torch.nn.Conv2d)):
                fake = WeightFakeQuant()
                parametrize.register_parametrization(module, "weight", fake)     # this renames the module's class
                self.weights.append((module, fake))
                kinds["Conv2d" if isinstance(module, torch.nn.Conv2d) else "Linear"] += 1
            elif isinstance(module, torch.nn.LayerNorm):
                kinds["LayerNorm"] += 1
            elif "GELU" in name:
                kinds["GELU"] += 1
            else:
                continue
            self.handles.append(module.register_forward_hook(self._hook()))
        self.input = ActFakeQuant()
        self.acts.append(self.input)
        self.handles.append(model.register_forward_pre_hook(lambda _, args: (self.input(args[0]), *args[1:])))
        self.kinds = kinds

    def _hook(self):
        fake = ActFakeQuant()
        self.acts.append(fake)
        return lambda _module, _inputs, output: fake(output) if torch.is_tensor(output) else output

    def to(self, device):
        for fake in self.acts:
            fake.to(device)
        return self

    def set(self, mode, update=False):
        for _, fake in self.weights:
            fake.on = mode == "quant"
        for fake in self.acts:
            fake.mode, fake.update = mode, update

    def remove(self):
        # Back to a plain model: the float weights the training moved, no hooks
        for handle in self.handles:
            handle.remove()
        for module, _ in self.weights:
            parametrize.remove_parametrizations(module, "weight", leave_parametrized=False)
        return self.model


def unit(embs):
    return embs / (np.linalg.norm(embs, axis=1, keepdims=True) + 1e-9)


def load_images(paths, spec, label):
    started = time.time()
    images = np.stack([lv.preprocess(ld.load_variant(path, MAX_SIDE, ADJUST), spec["mean"], spec["std"]) for path in paths])
    print(f"      {label}: {images.shape} ({images.nbytes / 1e6:.0f} MB), {time.time() - started:.0f} s")
    return images


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"      wrote {path.relative_to(ROOT)}: {len(rows)} rows")


def catalogues():
    catalogue = ld.catalogue(sets=(*ld.DEFAULT_SETS, "crops"))
    scored = catalogue[catalogue.split.isin(["gallery", "query"])].reset_index(drop=True)
    train = catalogue[catalogue.split == "train"].reset_index(drop=True)
    print(f"      catalogue: {len(catalogue)} images, {catalogue.cls.nunique()} members; "
          f"scored (gallery + query): {len(scored)}; train: {len(train)}")
    return scored, train


def train_stage(args):
    spec = lv.MODELS[KEY]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[1/6] data  (device: {torch.cuda.get_device_name(0) if device == 'cuda' else 'cpu, slow'})")
    scored, train = catalogues()
    train_images = load_images(train.path, spec, "train images")
    scored_images = load_images(scored.path, spec, "scored images")

    rows = []

    def score(label, model, note=""):
        embs = unit(lv.embed_batch(model, scored_images, device=device))
        fixed = lp.evaluate(scored, embs)
        cosine = float((embs * rows[0]["_embs"]).sum(axis=1).mean()) if rows else 1.0
        rows.append({"model": label, "rank5": round(fixed["rank5"], 4), "rank1": round(fixed["rank1"], 4),
                     "cosine_to_float": round(cosine, 4), "note": note, "_embs": embs})
        print(f"      {label:<30} rank5 {fixed['rank5']:.3f}  rank1 {fixed['rank1']:.3f}  cosine to float {cosine:.4f}")

    print("[2/6] float model: teacher embeddings and reference score")
    teacher = spec["load"]()
    targets = lv.embed_batch(teacher, train_images, device=device)
    print(f"      teacher embeddings of the train images: {targets.shape}")
    score("float", teacher)
    del teacher

    print("[3/6] simulated int8 attached to a fresh copy")
    student = spec["load"]().to(device).eval()
    sim = Simulated(student).to(device)
    print(f"      weights rounded in {len(sim.weights)} layers; outputs rounded at {len(sim.acts)} points "
          f"(the input, and {', '.join(f'{n} {k}' for k, n in sim.kinds.items())})")
    rng = np.random.default_rng(66)
    picked = np.sort(rng.choice(len(train_images), min(args.calibration, len(train_images)), replace=False))
    sim.set("observe")
    lv.embed_batch(student, train_images[picked], device=device)
    widest = max(float(fake.hi - fake.lo) for fake in sim.acts)
    print(f"      ranges measured on {len(picked)} train images; widest output range {widest:.1f}")

    print("[4/6] simulated int8, before any training")
    sim.set("quant")
    score("simulated int8, untrained", student, f"{len(picked)} calibration images")

    print(f"[5/6] QAT: {args.epochs} epochs, lr {args.lr}, batch {args.batch}, loss = 1 - cos(student_q(x), teacher(x))")
    started = time.time()
    sim.set("quant", update=True)
    lv.finetune_to_teacher(student, train_images, targets, epochs=args.epochs, batch_size=args.batch, lr=args.lr, device=device)
    sim.set("quant")
    print(f"      trained in {time.time() - started:.0f} s")
    score("simulated int8, after QAT", student, f"{args.epochs} epochs, lr {args.lr}")
    plain = sim.remove()
    score("QAT weights, rounding off", plain, "the model that is converted")

    print("[6/6] save")
    weights_file = lv.save_variant(plain, VARIANT, KEY, len(lv.transformer_blocks(plain)[1]))
    print(f"      wrote {weights_file.relative_to(ROOT)} ({weights_file.stat().st_size / 1e6:.0f} MB) and its .json")
    lp.embed_keys(scored.path, f"{VARIANT}-pt", lv.TorchSquash(plain, spec["mean"], spec["std"]),
                  max_side=MAX_SIDE, adjust=ADJUST, recompute=True)
    print(f"      cached the PyTorch embeddings of the scored images as {VARIANT}-pt")
    write_csv(OUT / "plantnet_train.csv", [{k: v for k, v in row.items() if k != "_embs"} for row in rows])

    lost_untrained = rows[0]["rank5"] - rows[1]["rank5"]
    lost_qat = rows[0]["rank5"] - rows[2]["rank5"]
    print(f"\nsummary: rank5 float {rows[0]['rank5']:.3f}; simulated int8 untrained {rows[1]['rank5']:.3f} "
          f"({-lost_untrained:+.3f}); after QAT {rows[2]['rank5']:.3f} ({-lost_qat:+.3f})")
    print("next, in a terminal on helena:")
    print("    INT8_PRUNED=1 QUANTS=dyn,int8 scripts/helena_convert.sh variants plantnet")
    print("    venv/bin/python util/qat_plantnet.py score")


def score_stage(args):
    spec = lv.MODELS[KEY]
    stem = spec["stem"]
    threads = os.cpu_count() or 4
    print("[1/3] data")
    scored, _ = catalogues()

    print("[2/3] PyTorch embeddings to compare with (cached; computed only if missing)")
    references = {
        stem: lp.embed_keys(scored.path, f"{stem}-pt", lp.Lazy(lambda: lv.TorchSquash(spec["load"](), spec["mean"], spec["std"])),
                            max_side=MAX_SIDE, adjust=ADJUST),
    }
    qat_meta = [meta for meta in lv.saved_variants(KEY) if meta["variant"] == VARIANT]
    if qat_meta:
        references[VARIANT] = lp.embed_keys(
            scored.path, f"{VARIANT}-pt", lp.Lazy(lambda: lv.TorchSquash(lv.load_saved(qat_meta[0]), spec["mean"], spec["std"])),
            max_side=MAX_SIDE, adjust=ADJUST)
    else:
        print(f"      no saved {VARIANT}: run `train` first; scoring the files of the original model only")
    print(f"      references: {', '.join(references)}")

    names = [f"{base}{suffix}" for base in (stem, VARIANT) for suffix in SUFFIXES]
    print(f"[3/3] through LiteRT ({threads} threads to embed, 4 for the ms column)")
    rows, missing = [], []
    for name in names:
        if any(name.endswith(f"-{kind}") for kind in args.skip):
            print(f"      skip  {name}: --skip")
            continue
        path = lc.WEIGHTS_DIR / f"{name}.tflite"
        if not path.exists():
            missing.append(name)
            print(f"      skip  {name}: no {path.relative_to(ROOT)}")
            continue
        source = stem if not name.startswith(VARIANT) else VARIANT
        embs = lp.embed_keys(scored.path, name,
                             lp.Lazy(lambda path=path: ll.LiteRTExtractor(path, scale=255.0, mean=spec["mean"], std=spec["std"], num_threads=threads)),
                             max_side=MAX_SIDE, adjust=ADJUST, recompute=args.recompute)
        fixed = lp.evaluate(scored, embs)
        cpu_ms, _ = ll.benchmark(path, n=10, warmup=2)
        own = float((embs * references[source]).sum(axis=1).mean()) if source in references else float("nan")
        original = float((embs * references[stem]).sum(axis=1).mean())
        rows.append({"file": path.name, "rank5": round(fixed["rank5"], 4), "rank1": round(fixed["rank1"], 4),
                     "cosine_to_its_float_model": round(own, 4), "cosine_to_original": round(original, 4),
                     "mb": round(path.stat().st_size / 1e6, 2), "cpu_ms": round(cpu_ms, 1)})
        print(f"      {name:<28} rank5 {fixed['rank5']:.3f}  rank1 {fixed['rank1']:.3f}  cosine to its float model {own:.4f}  "
              f"to the original {original:.4f}  {rows[-1]['mb']:.1f} MB  {cpu_ms:.0f} ms")
    if not rows:
        sys.exit("no .tflite found: convert first (see `train`'s last lines)")
    write_csv(OUT / "plantnet_litert.csv", rows)
    print(f"\nsummary: {len(rows)} files scored, {len(missing)} not there ({', '.join(missing) or 'none'})")
    by_name = {row["file"]: row for row in rows}
    before, after = by_name.get(f"{stem}-int8.tflite"), by_name.get(f"{VARIANT}-int8.tflite")
    if before and after:
        print(f"int8 rank5: {before['rank5']:.3f} without QAT -> {after['rank5']:.3f} with QAT "
              f"(float: {by_name.get(f'{stem}.tflite', {}).get('rank5', float('nan')):.3f})")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("stage", choices=["train", "score"])
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--calibration", type=int, default=200, help="train images used to measure the output ranges (default 200)")
    parser.add_argument("--skip", nargs="*", default=[], help="score: leave out these quantizations, e.g. --skip int16 (slow)")
    parser.add_argument("--recompute", action="store_true", help="score: embed through LiteRT again instead of using the cache")
    args = parser.parse_args()
    print(f"QAT test, {KEY} ({lv.MODELS[KEY]['stem']}), stage: {args.stage}")
    train_stage(args) if args.stage == "train" else score_stage(args)


if __name__ == "__main__":
    main()
