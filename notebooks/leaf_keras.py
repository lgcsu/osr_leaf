# Keras / TensorFlow side: ImageNet backbones as extractors, and the small trainable head.
# Only needed for training and one-off conversions; inference goes through leaf_litert.
import os
os.environ.setdefault("KERAS_BACKEND", "tensorflow")   # must precede any keras import

import keras

import leaf_cache as lc
import leaf_litert as ll

CROP_SIZE = (224, 224)

# include_top=False + pooling="avg" turns a classifier into an embedding model.
# Both rescale pixels inside the model, so their extractors take raw 0..255 (scale=1).
BACKBONES = {
    "efficientnet_b0": lambda: keras.applications.EfficientNetB0(
        include_top=False, weights="imagenet", pooling="avg", input_shape=CROP_SIZE + (3,)),
    "mobilenet_v3_small": lambda: keras.applications.MobileNetV3Small(
        include_top=False, weights="imagenet", pooling="avg", input_shape=CROP_SIZE + (3,)),
}


def export_tflite(model, name, quantize=None, representative=None, recompute=False):
    # Keras model -> SavedModel -> weights/<name>[-<quantize>].tflite, cached.
    out_path = lc.WEIGHTS_DIR / (name + (f"-{quantize}" if quantize else "") + ".tflite")
    if out_path.exists() and not recompute:
        return out_path
    saved = lc.WEIGHTS_DIR / f"{name}.savedmodel"
    try:
        model.export(str(saved), verbose=False)            # Keras 3 -> TensorFlow SavedModel, without the signature dump
    except TypeError:                                      # older Keras: no verbose argument
        model.export(str(saved))
    return ll.convert_saved_model(saved, out_path, quantize, representative, recompute=True)


def backbone_tflite(name, quantize=None, recompute=False):
    # Path to the converted backbone. Keras downloads ImageNet weights to ~/.keras once; the .tflite is
    # cached in weights/, so the Keras model is only built when the .tflite is missing.
    out_path = lc.WEIGHTS_DIR / (name + (f"-{quantize}" if quantize else "") + ".tflite")
    if out_path.exists() and not recompute:
        return out_path
    return export_tflite(BACKBONES[name](), name, quantize, recompute=recompute)


def backbone_extractor(name, quantize=None):
    return ll.LiteRTExtractor(backbone_tflite(name, quantize), scale=1.0)


# ----- Trainable head on top of any frozen extractor -----

def build_head(in_dim, n_classes, emb_dim=128, scale=16.0, lr=1e-3):
    # feature -> Dense(emb_dim) -> unit length = embedding e -> Dense(n_classes, no bias) -> x scale -> softmax
    # L = -log( exp(s * w_y . e) / sum_j exp(s * w_j . e) ), |e| = 1. Without s the logits of a unit vector
    # are too small for the softmax to get confident.
    inp = keras.Input((in_dim,))
    x = keras.layers.Dense(emb_dim)(inp)
    emb = keras.layers.UnitNormalization(name="embedding")(x)
    logits = keras.layers.Dense(n_classes, use_bias=False)(emb)
    logits = keras.layers.Rescaling(scale)(logits)
    model = keras.Model(inp, logits)
    model.compile(optimizer=keras.optimizers.Adam(lr),
                  loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                  metrics=["accuracy"])
    return model


def train_head(x_train, y_train, val=None, n_classes=None, epochs=100, batch_size=32, seed=66, log_every=10,
               **head_kwargs):
    # y are integer class indices. Returns (embedder, history): the embedder maps features to the
    # trained unit-length embedding; the class layer is dropped (it is only a training aid).
    # Stops early when the validation loss has not improved for 10 epochs, and keeps the best weights.
    keras.utils.set_random_seed(seed)
    head = build_head(x_train.shape[1], n_classes or int(y_train.max()) + 1, **head_kwargs)
    monitor = "val_loss" if val is not None else "loss"

    def progress(epoch, logs):
        if (epoch + 1) % log_every == 0:
            print(f"    epoch {epoch + 1}: " + "  ".join(f"{k} {v:.3f}" for k, v in logs.items()), flush=True)

    history = head.fit(
        x_train, y_train, validation_data=val, epochs=epochs, batch_size=batch_size, verbose=0,
        callbacks=[keras.callbacks.EarlyStopping(monitor=monitor, patience=10, restore_best_weights=True),
                   keras.callbacks.LambdaCallback(on_epoch_end=progress)],
    )
    return keras.Model(head.input, head.get_layer("embedding").output), history


def cached_head(name, train, recompute=False):
    # weights/<name>.keras if it exists, else train() -> (embedder, history), save, return. history is None on a hit.
    path = lc.WEIGHTS_DIR / f"{name}.keras"
    if path.exists() and not recompute:
        return keras.models.load_model(path), None
    embedder, history = train()
    path.parent.mkdir(parents=True, exist_ok=True)
    embedder.save(path)
    return embedder, history
