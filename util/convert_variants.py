#!/usr/bin/env python3
"""Build the .tflite variants of BioCLIP and Pl@ntNet: pruned models saved by 16_vit_prune_quantize, and
quantized copies of every float model. Run ON helena, in the conversion environment:

    scripts/helena_convert.sh variants bioclip
    scripts/helena_convert.sh variants plantnet
    scripts/helena_convert.sh variants all

Per model:
  1. float32   weights/<stem>.tflite (converted earlier; converted now if missing)
  2. pruned    every weights/vit/<variant>.json -> weights/<variant>.tflite
  3. quantized every float .tflite above -> <name>-dyn.tflite (8-bit weights, float activations, no calibration)
               and, for the unpruned model, <name>-int8.tflite (8-bit weights and activations, calibrated on
               data/cache/calibration_<key>.npy, which the notebook writes)

Existing files are kept (RECOMPUTE=1 rebuilds). A step that fails is reported and the rest carry on.
Knobs: QUANTS="dyn,int8"   CALIBRATION=100 (images used)   INT8_PRUNED=1 (int8 for pruned variants too)
       ONLY="plantnet_vits,plantnet_vits-qat"   quantize these float models only

Quantizations (QUANTS), all 8-bit weights:
  dyn        float activations
  int8       8-bit activations, each range = the min / max seen in calibration
  int16      16-bit activations
  int8mse    int8, each range picked from a histogram to minimize rounding error (clips outliers)
  int8fn     int8, with the layer-norm and softmax steps left in float (FLOAT_OPS)
  int8msefn  both
Knob: FLOAT_OPS="MEAN,SQUARED_DIFFERENCE,RSQRT,SQRT,DIV,SOFTMAX"   the operations int8fn leaves in float
"""
import importlib
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "notebooks"))

import numpy as np

# kind -> (recipe function, its arguments, leave FLOAT_OPS in float)
MSE = {"activation_algorithm_params": {"range_method": "histogram_mse"}}
RECIPES = {
    "dyn": ("dynamic_wi8_afp32", {}, False),
    "int8": ("static_wi8_ai8", {}, False),
    "int16": ("static_wi8_ai16", {}, False),
    "int8mse": ("static_wi8_ai8", MSE, False),
    "int8fn": ("static_wi8_ai8", {}, True),
    "int8msefn": ("static_wi8_ai8", MSE, True),
}
FLOAT_OPS = [op for op in os.environ.get("FLOAT_OPS", "MEAN,SQUARED_DIFFERENCE,RSQRT,SQRT,DIV,SOFTMAX").split(",") if op]
ONLY = [name for name in os.environ.get("ONLY", "").split(",") if name]
RECOMPUTE = os.environ.get("RECOMPUTE") == "1"
QUANTS = [q for q in os.environ.get("QUANTS", "dyn,int8").split(",") if q]
CALIBRATION = int(os.environ.get("CALIBRATION", "100"))
INT8_PRUNED = os.environ.get("INT8_PRUNED") == "1"

DONE, SKIPPED, FAILED = [], [], []


def mb(path):
    return path.stat().st_size / 1e6


def quantizer_modules():
    # The quantizer was renamed (ai-edge-quantizer -> litert-quantizer); the API is the same
    for package in ("litert_quantizer", "ai_edge_quantizer"):
        try:
            return package, importlib.import_module(f"{package}.quantizer"), importlib.import_module(f"{package}.recipe")
        except ImportError:
            continue
    return None, None, None


def signature_of(path):
    # -> (signature key, name of its first input), read from the model itself
    from ai_edge_litert.interpreter import Interpreter
    signatures = Interpreter(model_path=str(path)).get_signature_list()
    key = next(iter(signatures))
    return key, signatures[key]["inputs"][0]


def quantize(source, kind, calibration, quantizer, recipe):
    target = source.with_name(f"{source.stem}-{kind}.tflite")
    if target.exists() and not RECOMPUTE:
        print(f"      {target.name} exists ({mb(target):.1f} MB): kept")
        SKIPPED.append(target.name)
        return
    started = time.time()
    function, arguments, float_ops = RECIPES[kind]
    qt = quantizer.Quantizer(str(source))
    qt.load_quantization_recipe(getattr(recipe, function)(**arguments))
    if arguments:
        print(f"      {kind}: {function}({arguments})")
    if float_ops:
        names = importlib.import_module(f"{quantizer.__name__.rsplit('.', 1)[0]}.qtyping").TFLOperationName
        for op in FLOAT_OPS:
            qt.update_quantization_recipe(regex=".*", operation_name=getattr(names, op), algorithm_key="no_quantize")
        print(f"      {kind}: left in float: {', '.join(FLOAT_OPS)}")
    if qt.need_calibration:
        if calibration is None:
            raise FileNotFoundError("no calibration file: run section 3 of 16_vit_prune_quantize first")
        key, input_name = signature_of(source)
        print(f"      calibrating on {len(calibration)} images (signature {key!r}, input {input_name!r})")
        result = qt.quantize(qt.calibrate({key: [{input_name: image[None]} for image in calibration]}))
    else:
        result = qt.quantize()
    result.export_model(str(target), overwrite=True)
    print(f"      {target.name}: {mb(source):.1f} -> {mb(target):.1f} MB, {time.time() - started:.0f} s")
    DONE.append(target.name)


def attempt(label, step):
    try:
        step()
    except Exception as error:                              # report and carry on with the other variants
        print(f"      FAILED {label}: {type(error).__name__}: {str(error)[:300]}")
        FAILED.append(label)


def build(key):
    import leaf_cache as lc
    import leaf_torch as lt
    import leaf_vit as lv

    spec = lv.MODELS[key]
    print(f"\n==> {key}: stem {spec['stem']}")

    print("  [1/3] float32 model")
    base = lc.WEIGHTS_DIR / f"{spec['stem']}.tflite"
    if base.exists():
        print(f"      {base.name} exists ({mb(base):.1f} MB): kept")
    else:
        print(f"      converting {base.name}")
        attempt(base.name, lambda: lt.to_litert(spec["load"](), spec["stem"], lv.INPUT_SIZE))
    floats = [(base, False)] if base.exists() else []

    saved = lv.saved_variants(key)
    print(f"  [2/3] pruned variants saved by the notebook: {len(saved)}")
    for meta in saved:
        target = lc.WEIGHTS_DIR / f"{meta['variant']}.tflite"
        if target.exists() and not RECOMPUTE:
            print(f"      {target.name} exists ({mb(target):.1f} MB): kept")
            SKIPPED.append(target.name)
        else:
            print(f"      converting {meta['variant']} ({meta['blocks']} blocks)")

            def convert(meta=meta, target=target):
                started = time.time()
                lt.to_litert(lv.load_saved(meta), meta["variant"], lv.INPUT_SIZE, RECOMPUTE)
                print(f"      {target.name}: {mb(target):.1f} MB, {time.time() - started:.0f} s")
                DONE.append(target.name)
            attempt(target.name, convert)
        if target.exists():
            floats.append((target, True))

    package, quantizer, recipe = quantizer_modules()
    print(f"  [3/3] quantizing {len(floats)} float models: {QUANTS}  (quantizer package: {package})")
    if quantizer is None:
        print("      no quantizer installed in this environment. Install one of:")
        print("        venv-convert/bin/pip install litert-quantizer      (current name)")
        print("        venv-convert/bin/pip install ai-edge-quantizer     (old name, same API)")
        FAILED.append(f"{key}: quantizer missing")
        return
    calibration_file = lc.CACHE_DIR / f"calibration_{key}.npy"
    calibration = np.load(calibration_file)[:CALIBRATION] if calibration_file.exists() else None
    print(f"      calibration: {calibration_file.name} " + (f"{calibration.shape}" if calibration is not None else "missing"))
    if ONLY:
        floats = [(source, pruned) for source, pruned in floats if source.stem in ONLY]
        print(f"      ONLY: {len(floats)} of them kept: {[source.stem for source, _ in floats]}")
    unknown = [kind for kind in QUANTS if kind not in RECIPES]
    if unknown:
        print(f"      unknown quantization {unknown}: use {', '.join(RECIPES)}")
        FAILED.append(f"{key}: unknown quantization {unknown}")
    for source, pruned in floats:
        for kind in [kind for kind in QUANTS if kind in RECIPES]:
            if kind != "dyn" and pruned and not INT8_PRUNED:
                continue
            attempt(f"{source.stem}-{kind}", lambda source=source, kind=kind: quantize(source, kind, calibration, quantizer, recipe))


def main():
    import leaf_vit as lv
    wanted = sys.argv[1:] or ["all"]
    keys = list(lv.MODELS) if "all" in wanted else wanted
    unknown = [k for k in keys if k not in lv.MODELS]
    if unknown:
        sys.exit(f"unknown model {unknown}: use {', '.join(lv.MODELS)} or all")
    print(f"models: {keys}   quantizations: {QUANTS}   calibration images: {CALIBRATION}   RECOMPUTE={int(RECOMPUTE)}")
    for key in keys:
        build(key)
    print(f"\nsummary: {len(DONE)} built, {len(SKIPPED)} kept, {len(FAILED)} failed")
    for name in DONE:
        print(f"    built   {name}")
    for name in FAILED:
        print(f"    FAILED  {name}")
    print("next: fetch nothing yet; run sections 4 and 5 of 16_vit_prune_quantize in the normal kernel")


if __name__ == "__main__":
    main()
