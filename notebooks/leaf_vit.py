# Pruning the two transformer extractors (BioCLIP ViT-B/16, Pl@ntNet ViT-S/16) in PyTorch, and saving the
# pruned weights so util/convert_variants.py can turn them into .tflite in the conversion environment.
# Used by 16_vit_prune_quantize (normal kernel, GPU) and by util/convert_variants.py (venv-convert, CPU).
import json
import zlib
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import leaf_cache as lc
import leaf_clip as lclip
import leaf_plantnet as lplant

VARIANT_DIR = lc.WEIGHTS_DIR / "vit"            # <variant>.pt (weights) + <variant>.json (how to rebuild it)
INPUT_SIZE = 224

# key -> stem of its .tflite / variant names, how to load it, and its input normalization
MODELS = {
    "bioclip": {"stem": lclip.name(), "load": lambda: lclip.load()[0], "mean": lclip.MEAN, "std": lclip.STD},
    "plantnet": {"stem": f"plantnet_{lplant.ARCH}", "load": lambda: lplant.load()[0],
                 "mean": lplant.MEAN, "std": lplant.STD},
}


def preprocess(crop, mean, std):
    # Exactly what LiteRTExtractor does on the Pi: squash to 224x224, 0..1, normalize, channels first
    x = np.asarray(crop.convert("RGB").resize((INPUT_SIZE, INPUT_SIZE), Image.Resampling.BICUBIC), dtype=np.float32) / 255.0
    x = (x - np.array(mean, np.float32)) / np.array(std, np.float32)
    return x.transpose(2, 0, 1)


class TorchSquash:
    # crop (PIL image) -> unit-length embedding, PyTorch model, the Pi's preprocessing
    def __init__(self, model, mean, std, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.eval().to(self.device)
        self.mean, self.std = mean, std

    def __call__(self, crop):
        x = torch.from_numpy(preprocess(crop, self.mean, self.std))[None].to(self.device)
        with torch.inference_mode():
            vector = self.model(x).reshape(-1).float().cpu().numpy()
        return vector / (np.linalg.norm(vector) + 1e-9)


def embed_batch(model, images, batch_size=64, device=None):
    # images: (n, 3, 224, 224) float32, already preprocessed -> (n, d) raw embeddings
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = model.eval().to(device)
    out = []
    with torch.inference_mode():
        for start in range(0, len(images), batch_size):
            out.append(model(torch.from_numpy(images[start:start + batch_size]).to(device)).float().cpu().numpy())
    return np.concatenate(out)


# ----- A. Depth: drop the last transformer blocks -----

def transformer_blocks(model):
    # -> (dotted name, the block list): the longest ModuleList / Sequential whose items are all one class
    best = None
    for name, module in model.named_modules():
        if isinstance(module, (torch.nn.ModuleList, torch.nn.Sequential)) and len(module) >= 4:
            if len({type(child) for child in module}) == 1 and (best is None or len(module) > len(best[1])):
                best = (name, module)
    if best is None:
        raise ValueError("no list of transformer blocks found in this model")
    return best


def keep_blocks(model, n):
    # Keep the first n blocks; the final norm and projection stay, so the embedding keeps its length
    name, blocks = transformer_blocks(model)
    if not 1 <= n <= len(blocks):
        raise ValueError(f"cannot keep {n} of {len(blocks)} blocks")
    parent = model
    *path, attr = name.split(".")
    for part in path:
        parent = getattr(parent, part)
    setattr(parent, attr, type(blocks)(list(blocks)[:n]) if isinstance(blocks, torch.nn.ModuleList)
            else torch.nn.Sequential(*list(blocks)[:n]))
    return model


# ----- B. Magnitude: zero the smallest weights of every matrix inside the blocks -----

def block_matrices(model):
    # Every 2-D weight inside the transformer blocks (attention and MLP matrices); biases and norms are left
    name, _ = transformer_blocks(model)
    return [(n, p) for n, p in model.named_parameters() if n.startswith(name + ".") and p.ndim == 2]


def magnitude_masks(model, sparsity):
    # Per matrix: mask out the `sparsity` share with the smallest |w|. -> [(parameter, 0/1 mask)]
    masks = []
    for _, p in block_matrices(model):
        k = int(p.numel() * sparsity)
        if k < 1:
            continue
        threshold = p.detach().abs().flatten().kthvalue(k).values
        masks.append((p, (p.detach().abs() > threshold).to(p.dtype)))
    return masks


def apply_masks(masks):
    with torch.no_grad():
        for p, mask in masks:
            p.mul_(mask.to(p.device))


def nonzero_share(model):
    total = sum(p.numel() for p in model.parameters())
    return sum(int(torch.count_nonzero(p)) for p in model.parameters()) / total


def count_params(model):
    return sum(p.numel() for p in model.parameters())


# ----- Fine-tune without labels: match the unpruned model's embeddings -----

def finetune_to_teacher(student, images, targets, masks=(), epochs=5, batch_size=16, lr=1e-5, seed=66, device=None):
    # loss = 1 - cos(student(x), teacher(x)), on preprocessed images (n, 3, 224, 224) and teacher embeddings (n, d).
    # Masked weights are re-zeroed after every step. Prints the mean cosine per epoch (1 = matches the teacher).
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    student = student.to(device).eval()                     # eval: no dropout; gradients still flow
    for p in student.parameters():
        p.requires_grad_(True)
    optimizer = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=0.0)
    rng = np.random.default_rng(seed)
    targets = torch.from_numpy(np.asarray(targets, dtype=np.float32))
    for epoch in range(1, epochs + 1):
        order, total = rng.permutation(len(images)), 0.0
        for start in range(0, len(order), batch_size):
            index = np.sort(order[start:start + batch_size])
            x = torch.from_numpy(images[index]).to(device)
            cosine = torch.nn.functional.cosine_similarity(student(x).float(), targets[index].to(device), dim=1)
            loss = (1 - cosine).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            apply_masks(masks)
            total += float(cosine.sum())
        print(f"    epoch {epoch}/{epochs}: mean cosine to the teacher {total / len(order):.4f}")
    for p in student.parameters():
        p.requires_grad_(False)
    return student.eval()


# ----- Saving a pruned model for the conversion environment -----

def save_variant(model, variant, key, blocks):
    # weights/vit/<variant>.pt + .json. `blocks` = how many transformer blocks the model has left.
    VARIANT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, VARIANT_DIR / f"{variant}.pt")
    (VARIANT_DIR / f"{variant}.json").write_text(json.dumps({"variant": variant, "model": key, "blocks": blocks}, indent=1))
    return VARIANT_DIR / f"{variant}.pt"


def saved_variants(key):
    # -> the saved variants of one model, as their .json contents
    found = [json.loads(path.read_text()) for path in sorted(VARIANT_DIR.glob("*.json"))]
    return [meta for meta in found if meta["model"] == key]


def load_saved(meta):
    # Rebuild a saved variant: load the full model, drop to its block count, load its weights
    model = keep_blocks(MODELS[meta["model"]]["load"](), meta["blocks"])
    model.load_state_dict(torch.load(VARIANT_DIR / f"{meta['variant']}.pt", map_location="cpu"), strict=True)
    return model.eval()


def gzip_mb(path):
    # Size after gzip, read in pieces (the BioCLIP file is 345 MB)
    total = 0
    compressor = zlib.compressobj(6, zlib.DEFLATED, 31)
    with open(Path(path), "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            total += len(compressor.compress(chunk))
    return (total + len(compressor.flush())) / 1e6
