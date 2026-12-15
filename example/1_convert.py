#!/usr/bin/env python3
"""Step 1: make the .tflite files in out/weights/. Run on the desktop.

    python 1_convert.py keras mobilenet_v3_small            float32, dynamic range and int8
    python 1_convert.py keras all --quant float32 dyn
    python 1_convert.py vit bioclip                          float32 and dynamic range
    python 1_convert.py vit plantnet --quant float32

Keras models (needs tensorflow, keras):   efficientnet_b0, mobilenet_v3_small, mobilenet_v3_small-minimal
Transformers (needs torch, litert-torch, in their own environment: see requirements.txt):
    bioclip   BioCLIP ViT-B/16 image tower, through open_clip
    plantnet  Pl@ntNet-300K ViT-S; clones the Pl@ntNet repo, and needs `hf auth login` for its DINOv3 backbone

Quantization:
    float32   as trained
    dyn       dynamic range: 8-bit weights, float activations, no calibration
    int8      8-bit weights and activations, calibrated on 200 train-day photos (Keras models only)

Existing files are kept; --force rebuilds them.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

import leaf

SIZE = (leaf.INPUT_SIZE, leaf.INPUT_SIZE)
CALIBRATION_PHOTOS = 200
KERAS_MODELS = {    # name -> (keras.applications class, extra settings)
    "efficientnet_b0": ("EfficientNetB0", {}),
    "mobilenet_v3_small": ("MobileNetV3Small", {}),
    "mobilenet_v3_small-minimal": ("MobileNetV3Small", {"minimalistic": True}),
}
VIT_MODELS = ("bioclip", "plantnet")
THIRD_PARTY = leaf.OUT / "third_party"
BUILT, KEPT, FAILED = [], [], []


def target(name, quant):
    return leaf.WEIGHTS / (name + ("" if quant == "float32" else f"-{quant}") + ".tflite")


def wanted(path, force):
    if path.exists() and not force:
        print(f"    {path.name} exists ({path.stat().st_size / 1e6:.1f} MB): kept")
        KEPT.append(path.name)
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    return True


def built(path, started):
    print(f"    {path.name}: {path.stat().st_size / 1e6:.1f} MB, {time.time() - started:.0f} s")
    BUILT.append(path.name)


# ----- Keras backbones: Keras -> SavedModel -> .tflite -----

def calibration_inputs(photos):
    # What the int8 converter watches to set its ranges: train-day photos, as the model sees them (raw 0..255)
    from PIL import Image
    train = [photo for photo in leaf.catalogue(photos) if photo.split == "train"]
    drawn = np.random.default_rng(leaf.SEED).choice(len(train), min(CALIBRATION_PHOTOS, len(train)), replace=False)
    print(f"    calibration: {len(drawn)} of {len(train)} train-day photos (seed {leaf.SEED})")
    return [np.asarray(Image.open(leaf.prepared(train[i])).convert("RGB").resize(SIZE, Image.Resampling.BICUBIC), np.float32)[None]
            for i in drawn]


def convert_keras(name, quants, photos, force):
    import keras
    import tensorflow as tf
    todo = [quant for quant in quants if wanted(target(name, quant), force)]
    if not todo:
        return
    # include_top=False + pooling="avg": a classifier becomes an embedding model
    builder, extra = KERAS_MODELS[name]
    model = getattr(keras.applications, builder)(include_top=False, weights="imagenet", pooling="avg", input_shape=SIZE + (3,), **extra)
    saved = leaf.WEIGHTS / f"{name}.savedmodel"
    model.export(str(saved), verbose=False)
    print(f"    {name}: {model.count_params() / 1e6:.2f} M parameters, embedding length {model.output_shape[-1]}")
    for quant in todo:
        started = time.time()
        converter = tf.lite.TFLiteConverter.from_saved_model(str(saved))
        if quant != "float32":
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
        if quant == "int8":
            samples = calibration_inputs(photos)
            converter.representative_dataset = lambda: ([sample] for sample in samples)
            converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
            converter.inference_input_type = converter.inference_output_type = tf.int8
        target(name, quant).write_bytes(converter.convert())
        built(target(name, quant), started)


# ----- Transformers: PyTorch -> .tflite, then the LiteRT quantizer -----

def load_bioclip():
    import open_clip
    clip, _, _ = open_clip.create_model_and_transforms("hf-hub:imageomics/bioclip", cache_dir=str(leaf.WEIGHTS / "open_clip"))
    return clip.visual                      # the image tower only: image -> 512 numbers


def load_plantnet():
    import torch
    from huggingface_hub import hf_hub_download
    repo = THIRD_PARTY / "PlantNet-300K"
    if not repo.exists():
        repo.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/plantnet/PlantNet-300K", str(repo)], check=True)
    sys.path.insert(0, str(repo))
    from model import load_model            # the Pl@ntNet repo's own loader
    checkpoint = hf_hub_download("PlantNet/plantnet-300k-v2-vits", "model.pth", local_dir=str(leaf.WEIGHTS / "plantnet"))

    class EmbeddingOnly(torch.nn.Module):   # the model returns (embedding, logits); keep the embedding
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, x):
            return self.model(x)[0]

    return EmbeddingOnly(load_model("vits", checkpoint, device="cpu"))


def convert_vit(name, quants, force):
    stem = "plantnet_vits" if name == "plantnet" else name
    base = target(stem, "float32")
    if wanted(base, force):
        import litert_torch
        import torch
        started = time.time()
        model = (load_bioclip if name == "bioclip" else load_plantnet)().eval().cpu()
        litert_torch.convert(model, (torch.randn(1, 3, *SIZE),)).export(str(base))
        built(base, started)
    if "dyn" in quants and wanted(target(stem, "dyn"), force):
        from litert_quantizer import quantizer, recipe      # older installs: ai_edge_quantizer, same API
        started = time.time()
        job = quantizer.Quantizer(str(base))
        job.load_quantization_recipe(recipe.dynamic_wi8_afp32())
        job.quantize().export_model(str(target(stem, "dyn")), overwrite=True)
        built(target(stem, "dyn"), started)
    if "int8" in quants:
        print(f"    {stem}: int8 not built here (it broke both transformers: Rank-5 fell to chance)")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("family", choices=("keras", "vit"))
    parser.add_argument("models", nargs="+", help="model names, or all")
    parser.add_argument("--quant", nargs="+", choices=("float32", "dyn", "int8"), help="default: all the family supports")
    parser.add_argument("--photos", type=Path, help="photo folder for int8 calibration (default: the project's)")
    parser.add_argument("--force", action="store_true", help="rebuild files that exist")
    args = parser.parse_args()

    known = list(KERAS_MODELS) if args.family == "keras" else list(VIT_MODELS)
    models = known if "all" in args.models else args.models
    unknown = [model for model in models if model not in known]
    if unknown:
        raise SystemExit(f"unknown {args.family} model {unknown}: choose from {known}")
    quants = args.quant or (["float32", "dyn", "int8"] if args.family == "keras" else ["float32", "dyn"])
    print(f"converting {models} as {quants} -> {leaf.WEIGHTS}")

    for number, model in enumerate(models, start=1):
        print(f"[{number}/{len(models)}] {model}")
        try:
            convert_keras(model, quants, args.photos, args.force) if args.family == "keras" else convert_vit(model, quants, args.force)
        except Exception as error:                          # report, carry on with the next model
            print(f"    FAILED: {type(error).__name__}: {str(error)[:300]}")
            FAILED.append(model)

    print(f"\nSummary: {len(BUILT)} built, {len(KEPT)} kept, {len(FAILED)} failed")
    for name in BUILT:
        print(f"  built   {name}")
    for name in FAILED:
        print(f"  FAILED  {name}")
    print("  next: python 2_pack.py out/weights/<model>.tflite")
    sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
    main()
