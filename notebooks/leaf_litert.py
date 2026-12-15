# LiteRT plumbing shared by every model: interpreter, (de)quantisation, a generic crop -> embedding
# extractor, timing, and SavedModel -> .tflite conversion. Inference needs only numpy, pillow, ai-edge-litert.
import time
from pathlib import Path

import numpy as np
from PIL import Image

import leaf_cache as lc

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

XNNPACK_REFUSED = set()     # paths of models that fell back to the built-in kernels (filled by load_interpreter)


def quantize_input(x, detail):
    # float array -> the dtype the model wants. A quantised input stores  x / scale + zero_point  as an integer.
    if detail["dtype"] == np.float32:
        return x.astype(np.float32)
    scale, zero_point = detail["quantization"]
    limits = np.iinfo(detail["dtype"])
    return np.clip(np.round(x / scale + zero_point), limits.min, limits.max).astype(detail["dtype"])


def dequant(x, detail):
    # The reverse: integer -> float. scale == 0 means the tensor was never quantised.
    scale, zero_point = detail["quantization"]
    return x.astype(np.float32) if scale == 0 else (x.astype(np.float32) - zero_point) * scale


def load_interpreter(path, num_threads=4, keep_tensors=False):
    # keep_tensors=True keeps intermediate tensors readable after invoke (needed to read a feature map); costs memory
    from ai_edge_litert.interpreter import Interpreter, OpResolverType
    settings = dict(model_path=str(path), num_threads=num_threads, experimental_preserve_all_tensors=keep_tensors)
    interp = Interpreter(**settings)
    try:
        interp.allocate_tensors()
    except RuntimeError as error:
        # XNNPACK (the default fast CPU path) cannot prepare some quantized graphs: run on the built-in kernels instead
        print(f"    {Path(path).name}: XNNPACK refused the model ({str(error).strip().splitlines()[-1][:100]}); "
              "using the built-in kernels, so its time is not comparable with the XNNPACK rows")
        interp = Interpreter(**settings, experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
        interp.allocate_tensors()
        XNNPACK_REFUSED.add(str(path))
    return interp


def invoke(interp, x):
    interp.set_tensor(interp.get_input_details()[0]["index"], x)
    interp.invoke()
    return [dequant(interp.get_tensor(o["index"]), o) for o in interp.get_output_details()]


def describe(path):
    # Input / output shapes and types: the first thing to look at for a freshly converted model
    interp = load_interpreter(path)
    print(f"{Path(path).name}: {Path(path).stat().st_size / 1e6:.1f} MB")
    for kind, details in [("in ", interp.get_input_details()), ("out", interp.get_output_details())]:
        for detail in details:
            print(kind, detail["index"], detail["name"], detail["shape"], detail["dtype"].__name__, detail["quantization"])


class LiteRTExtractor:
    """crop (PIL image) -> unit-length embedding, through a .tflite model.

    scale: pixel values are divided by this first (255 -> 0..1; 1 -> raw 0..255, for Keras models that
           rescale inside the model)
    mean / std: per-channel normalisation applied after scaling (None = skip)
    Channel order is read off the model: (1, 3, h, w) inputs get NCHW, anything else NHWC.
    """

    def __init__(self, path, scale=255.0, mean=None, std=None, resample=Image.Resampling.BICUBIC,
                 output=0, num_threads=4):
        self.path = Path(path)
        self.interp = load_interpreter(path, num_threads)
        self.inp = self.interp.get_input_details()[0]
        shape = [int(v) for v in self.inp["shape"]]
        self.nchw = shape[1] == 3
        h, w = (shape[2], shape[3]) if self.nchw else (shape[1], shape[2])
        self.size = (w, h)                      # PIL wants (w, h)
        self.scale, self.mean, self.std = scale, mean, std
        self.resample = resample
        self.output = output                    # which output tensor holds the embedding

    def preprocess(self, crop):
        # Plain resize to the model's input size (squashes the aspect ratio). TODO: center crop instead?
        x = np.asarray(crop.convert("RGB").resize(self.size, self.resample), dtype=np.float32) / self.scale
        if self.mean is not None:
            x = (x - np.array(self.mean, np.float32)) / np.array(self.std, np.float32)
        if self.nchw:
            x = x.transpose(2, 0, 1)
        return quantize_input(x[None], self.inp)

    def __call__(self, crop):
        vector = invoke(self.interp, self.preprocess(crop))[self.output].reshape(-1)
        return vector / (np.linalg.norm(vector) + 1e-9)

    @property
    def size_mb(self):
        return self.path.stat().st_size / 1e6


def benchmark(path, n=50, warmup=5, num_threads=4):
    # Model-only latency on a blank input: (mean ms, std ms). Run on the Pi for the report numbers.
    interp = load_interpreter(path, num_threads)
    inp = interp.get_input_details()[0]
    x = np.zeros(inp["shape"], dtype=inp["dtype"])
    for _ in range(warmup):
        invoke(interp, x)
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        invoke(interp, x)
        times.append((time.perf_counter() - t0) * 1000)
    return float(np.mean(times)), float(np.std(times))


def convert_saved_model(saved_dir, out_path, quantize=None, representative=None, recompute=False):
    # TensorFlow SavedModel -> .tflite, cached at out_path.
    #   quantize=None    float32
    #   quantize="dyn"   dynamic range: 8-bit weights, float activations
    #   quantize="int8"  full integer; needs `representative`, a generator of [input array] samples
    def build(tmp):
        import tensorflow as tf     # lazy: only conversions need TensorFlow
        converter = tf.lite.TFLiteConverter.from_saved_model(str(saved_dir))
        if quantize:
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
        if quantize == "int8":
            converter.representative_dataset = representative
            converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
            converter.inference_input_type = tf.int8
            converter.inference_output_type = tf.int8
        tmp.write_bytes(converter.convert())

    return lc.cached_file(out_path, build, recompute)
