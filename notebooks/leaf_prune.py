# Pruning for the Keras backbones: depth cuts (A), magnitude pruning (B), and a label-free fine-tune.
# Training-side only: the Pi gets the resulting .tflite files.
import gzip
import os
os.environ.setdefault("KERAS_BACKEND", "tensorflow")   # must precede any keras import
from pathlib import Path

import numpy as np
import tensorflow as tf
for _gpu in tf.config.list_physical_devices("GPU"):
    tf.config.experimental.set_memory_growth(_gpu, True)    # take GPU memory as needed, not all of it: PyTorch notebooks can run alongside
import keras
from PIL import Image

import leaf_cache as lc
import leaf_data as ld
import leaf_litert as ll
import leaf_pipeline as lp


# ----- A. Depth pruning: stop the network early and pool there -----

def stage_ends(model):
    # Candidate cut points, in network order: the last residual Add at each channel width.
    # A stage is a run of blocks with the same width, so its last Add is where the stage's output is complete.
    last_add = {}
    for layer in model.layers:
        if isinstance(layer, keras.layers.Add):
            last_add[int(layer.output.shape[-1])] = layer       # a later Add of the same width replaces it
    return sorted(last_add.values(), key=model.layers.index)


def cut_at(model, layer):
    # Everything up to `layer`, then a global average: the embedding is that layer's channels
    pooled = keras.layers.GlobalAveragePooling2D(name="cut_pool")(layer.output)
    return keras.Model(model.input, pooled)


# ----- B. Magnitude pruning: zero the smallest weights of each layer -----

def prunable_kernels(model):
    # Kernels of ordinary convolutions (incl. 1x1) and dense layers: nearly all of the parameters.
    # Depthwise kernels, biases and BatchNorm are left alone.
    return [layer.kernel for layer in model.layers if isinstance(layer, (keras.layers.Conv2D, keras.layers.Dense))]


def magnitude_masks(model, sparsity):
    # Per kernel W: keep w where |w| > t, with t the `sparsity` quantile of |W|. -> [(kernel, 0/1 mask), ...]
    masks = []
    for kernel in prunable_kernels(model):
        weights = kernel.numpy()
        threshold = np.quantile(np.abs(weights), sparsity)
        masks.append((kernel, keras.ops.convert_to_tensor((np.abs(weights) > threshold).astype(weights.dtype))))
    return masks


def apply_masks(masks):
    for kernel, mask in masks:
        kernel.assign(kernel * mask)


def nonzero_share(model):
    # Share of ALL the model's parameters that are not zero
    weights = [w.numpy() for w in model.weights]
    return float(sum(np.count_nonzero(w) for w in weights) / sum(w.size for w in weights))


class KeepPruned(keras.callbacks.Callback):
    # An optimizer step moves the zeroed weights off zero; put them back after every batch
    def __init__(self, masks):
        super().__init__()
        self.masks = masks

    def on_train_batch_end(self, batch, logs=None):
        apply_masks(self.masks)


def finetune_to_teacher(student, images, targets, masks, epochs=5, batch_size=32, lr=1e-4, seed=66):
    # Label-free recovery: the pruned model learns to give the embedding the unpruned model gave for the
    # same image.  L = -cos(student(x), teacher(x)), so -1 is a perfect match.
    # BatchNorm is frozen (its statistics stay the pretrained ones); pruned weights stay zero.
    keras.utils.set_random_seed(seed)
    for layer in student.layers:
        if isinstance(layer, keras.layers.BatchNormalization):
            layer.trainable = False
    student.compile(optimizer=keras.optimizers.Adam(lr), loss=keras.losses.CosineSimilarity(axis=-1))
    history = student.fit(images, targets, epochs=epochs, batch_size=batch_size, shuffle=True, verbose=2,
                          callbacks=[KeepPruned(masks)])
    apply_masks(masks)
    return history


# ----- Size -----

def gzip_mb(path):
    # File size after gzip: zeroed weights only save space once the file is compressed
    return len(gzip.compress(Path(path).read_bytes(), compresslevel=6)) / 1e6


# ----- C. Channel pruning: remove expanded channels inside each inverted-residual block -----
#
# One block of EfficientNet:   x (C_in) -> expand 1x1 (E) -> depthwise (E) -> squeeze-excite (E) -> project 1x1 (C_out) [+ x]
# E is 6 x C_in and exists only inside the block, so channels of E can be removed without touching the
# residual stream: every block still takes C_in and returns C_out.

EXPAND, PROJECT = "_expand_conv", "_project_conv"


def expanded_blocks(model):
    # Block prefixes ("block2a", ...) that have an expand convolution, in network order
    names = {layer.name for layer in model.layers}
    return [layer.name[:-len(EXPAND)] for layer in model.layers
            if layer.name.endswith(EXPAND) and layer.name[:-len(EXPAND)] + PROJECT in names]


def channel_importance(model, block):
    # importance(c) = |weights that write channel c|_1 x |weights that read channel c|_1
    # A channel matters only if the expand convolution drives it AND the project convolution listens to it.
    written = np.abs(model.get_layer(block + EXPAND).kernel.numpy()).sum(axis=(0, 1, 2))
    read = np.abs(model.get_layer(block + PROJECT).kernel.numpy()).sum(axis=(0, 1, 3))
    return written * read


def channels_to_keep(model, ratio, min_channels=8):
    # Per block: the (sorted) indexes of the expanded channels that survive removing `ratio` of them
    keep = {}
    for block in expanded_blocks(model):
        importance = channel_importance(model, block)
        n_kept = max(min_channels, round(len(importance) * (1 - ratio)))
        keep[block] = np.sort(np.argsort(-importance)[:n_kept])
    return keep


def _block_of(layer_name, keep):
    return next((block for block in keep if layer_name.startswith(block + "_")), None)


def prune_channels(model, keep):
    # Rebuild the model with only the kept expanded channels, and copy the surviving weights across.
    # Three layers per block set the width (expand conv, squeeze-excite's expand conv, its reshape);
    # the depthwise convolution and the BatchNorms follow their input.
    def narrower(layer):
        config = layer.get_config()
        block = _block_of(layer.name, keep)
        if block is not None:
            n_kept = len(keep[block])
            if layer.name in (block + EXPAND, block + "_se_expand"):
                config["filters"] = n_kept
            if layer.name == block + "_se_reshape":
                config["target_shape"] = (1, 1, n_kept)
        return layer.__class__.from_config(config)

    pruned = keras.models.clone_model(model, clone_function=narrower)
    for new_layer in pruned.layers:
        if not new_layer.weights:
            continue                                # nothing to copy; the cloned input layer also has a new name
        block = _block_of(new_layer.name, keep)
        weights = []
        for old, new in zip(model.get_layer(new_layer.name).get_weights(), new_layer.get_weights()):
            for axis, (old_size, new_size) in enumerate(zip(old.shape, new.shape)):
                if old_size != new_size:            # this axis runs over the block's expanded channels
                    if block is None:
                        raise ValueError(f"{new_layer.name}: shape changed outside a pruned block")
                    old = np.take(old, keep[block], axis=axis)
            weights.append(old)
        new_layer.set_weights(weights)
        if hasattr(new_layer, "finalize_state"):
            new_layer.finalize_state()              # Normalization keeps a copy of its mean / variance
    return pruned


# ----- Inputs and scoring shared by the pruning notebooks -----

def load_inputs(paths, size=(224, 224), max_side=ld.MAX_SIDE, adjust="none"):
    # The pixels LiteRTExtractor feeds the Keras backbones: squashed to the input size, raw 0..255
    return np.stack([np.asarray(ld.load_variant(path, max_side, adjust).resize(size, Image.Resampling.BICUBIC),
                                dtype=np.float32) for path in paths])


def score_tflite(catalogue, variant, k=5, benchmark_runs=30):
    # weights/<variant>.tflite -> size, CPU time here, and accuracy from embeddings made through LiteRT:
    #   fixed split   gallery days enrol, query days ask (never touches the train days)
    #   k-fold        cross-day folds over every image, mean and std
    path = lc.WEIGHTS_DIR / f"{variant}.tflite"
    embs = lp.embed_keys(catalogue.path, variant, lp.Lazy(lambda: ll.LiteRTExtractor(path, scale=1.0)))
    is_scored = catalogue.split.isin(["gallery", "query"]).to_numpy()
    fixed = lp.evaluate(catalogue[is_scored].reset_index(drop=True), embs[is_scored])
    folds = lp.evaluate_kfold(catalogue, embs, k, by="day")
    cpu_ms, _ = ll.benchmark(path, n=benchmark_runs)
    return {"embedding": embs.shape[1], "tflite MB": path.stat().st_size / 1e6, "gzip MB": gzip_mb(path),
            "cpu ms": cpu_ms, "rank1": fixed["rank1"], "rank5": fixed["rank5"], "mAP": fixed["mAP"],
            "kfold rank1": folds["mean"]["rank1"], "kfold rank1 std": folds["std"]["rank1"],
            "kfold rank5": folds["mean"]["rank5"], "kfold rank5 std": folds["std"]["rank5"]}
