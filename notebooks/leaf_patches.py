# Boxes from the extractors' own patch features (experiment). Run on helena.
#
# BioCLIP (ViT-B/16) and Pl@ntNet (ViT-S/16) turn a 224 x 224 photo into a 14 x 14 grid of patch vectors before
# pooling them into the one embedding LEAF uses. Those vectors still know where they came from. Two boxers:
#   cluster   no training: group a photo's patches by similarity, box each connected group
#   head      a small trained layer on the frozen patch vectors: "is a box centered here, and how far are its sides"
# Both read the patch vectors after the last transformer block, with the Pi's preprocessing (squash to 224).
# For the Pi: export_patches converts the same model with two outputs (embedding, patch vectors), and the
# boxing itself is numpy (cluster_boxes, numpy_head_boxes), so it needs no PyTorch there.
#
# Boxes are [x1, y1, x2, y2] as fractions of the image; a prediction is [score, x1, y1, x2, y2].
import json
import time
from pathlib import Path

import numpy as np

import leaf_cache as lc
import leaf_detect as ldt

GRID = 14                       # 224 / 16 patches per side
BOX_DIR = lc.CACHE_DIR / "boxes"


# ----- Patch vectors, cached -----

def patch_reader(model_key, device=None):
    # -> read(img) -> (14, 14, d) patch vectors. A hook copies what the last transformer block returns.
    import torch
    import leaf_vit as lv
    spec = lv.MODELS[model_key]
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = spec["load"]().eval().to(device)
    name, blocks = lv.transformer_blocks(model)
    grabbed = {}
    blocks[-1].register_forward_hook(
        lambda module, inputs, output: grabbed.__setitem__("out", output[0] if isinstance(output, (tuple, list)) else output))
    state = {"told": False}

    def read(img):
        x = torch.from_numpy(lv.preprocess(img, spec["mean"], spec["std"]))[None].to(device)
        with torch.inference_mode():
            model(x)
        tokens = grabbed["out"].float()
        if tokens.shape[0] != 1 and tokens.shape[1] == 1:       # (tokens, batch, d) layout
            tokens = tokens.permute(1, 0, 2)
        if not state["told"]:
            extra = tokens.shape[1] - GRID * GRID
            print(f"    {model_key}: block list {name!r} ({len(blocks)} blocks), last block returns {tuple(tokens.shape)}: "
                  f"{extra} leading tokens (class / register) dropped, {GRID * GRID} patch vectors kept", flush=True)
            if extra < 0:
                raise ValueError(f"expected at least {GRID * GRID} tokens, got {tokens.shape[1]}")
            state["told"] = True
        return tokens[0, -GRID * GRID:].reshape(GRID, GRID, -1).cpu().numpy()
    return read


def patch_tokens(model_key, keys, recompute=False):
    # -> (len(keys), 14, 14, d) float32, cached as float16 in data/cache/patches/<model>__<variant>.npz
    import leaf_data as ld
    path = lc.CACHE_DIR / "patches" / f"{model_key}__{ld.variant_tag()}.npz"
    store = {}
    if path.exists() and not recompute:
        saved = np.load(path, allow_pickle=False)
        store = dict(zip(saved["keys"].tolist(), saved["tokens"]))
    keys = list(keys)
    todo = [k for k in keys if k not in store]
    print(f"patches [{model_key}]: {len(keys)} photos, {len(keys) - len(todo)} cached, {len(todo)} to read", flush=True)
    if todo:
        read, t0 = patch_reader(model_key), time.time()
        for i, key in enumerate(todo, start=1):
            store[key] = read(ld.load_variant(key)).astype(np.float16)
            if i % 100 == 0 or i == len(todo):
                print(f"    {i}/{len(todo)} read ({time.time() - t0:.0f} s)", flush=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        names = sorted(store)
        tmp = path.with_name(path.name + ".tmp.npz")
        np.savez(tmp, keys=np.array(names), tokens=np.stack([store[k] for k in names]))
        tmp.replace(path)
        print(f"    saved {path.name} ({path.stat().st_size / 1e6:.0f} MB)")
    return np.stack([store[k] for k in keys]).astype(np.float32)


def save_boxes(name, pred):
    # {key: [prediction, ...]} -> data/cache/boxes/<name>.json (util/pi_pack_mixed.py picks up every patch-*.json)
    BOX_DIR.mkdir(parents=True, exist_ok=True)
    path = BOX_DIR / f"{name}.json"
    path.write_text(json.dumps(pred))
    print(f"    boxes saved: {path.name} ({len(pred)} photos, {sum(len(p) for p in pred.values())} boxes)")
    return path


# ----- Boxer 1: cluster the patches (no training) -----

def kmeans(x, k, iters=25, seed=66):
    # x: unit-length rows. Cosine k-means; first centers are spread out (each new one far from those chosen).
    rng = np.random.default_rng(seed)
    centers = [x[int(rng.integers(len(x)))]]
    for _ in range(k - 1):
        nearest = np.max(np.stack([x @ c for c in centers]), axis=0)
        centers.append(x[int(np.argmin(nearest))])
    centers = np.stack(centers)
    for _ in range(iters):
        labels = np.argmax(x @ centers.T, axis=1)
        for j in range(k):
            if (labels == j).any():
                mean = x[labels == j].mean(axis=0)
                centers[j] = mean / (np.linalg.norm(mean) + 1e-9)
    return labels


def components(mask):
    # Groups of touching True cells (up / down / left / right). -> [[(row, col), ...], ...]
    seen, groups = np.zeros_like(mask, bool), []
    for r, c in zip(*np.nonzero(mask)):
        if seen[r, c]:
            continue
        stack, group = [(r, c)], []
        seen[r, c] = True
        while stack:
            y, x = stack.pop()
            group.append((y, x))
            for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if 0 <= ny < mask.shape[0] and 0 <= nx < mask.shape[1] and mask[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True
                    stack.append((ny, nx))
        groups.append(group)
    return groups


def cluster_boxes(tokens, k=4, min_patches=8, max_share=0.85, max_boxes=20):
    # tokens: (14, 14, d) for one photo -> predictions, largest group first. No confidence, so every score is 1.
    flat = tokens.reshape(GRID * GRID, -1)
    flat = flat - flat.mean(axis=0)                 # what differs between this photo's patches
    flat = flat / (np.linalg.norm(flat, axis=1, keepdims=True) + 1e-9)
    labels = kmeans(flat, k).reshape(GRID, GRID)
    found = []
    for j in range(k):
        for group in components(labels == j):
            if not min_patches <= len(group) <= max_share * GRID * GRID:
                continue
            rows, cols = [p[0] for p in group], [p[1] for p in group]
            found.append((len(group), [min(cols) / GRID, min(rows) / GRID, (max(cols) + 1) / GRID, (max(rows) + 1) / GRID]))
    found.sort(key=lambda item: -item[0])
    return [[1.0, *box] for _, box in found[:max_boxes]]


# ----- Boxer 2: a small trained head on the frozen patches -----

def head_targets(boxes):
    # Hand boxes of one photo -> (14, 14) "a box is centered here" and (14, 14, 4) distances to its four sides.
    # A patch is positive when its center is in the middle half of a box; the smallest such box wins.
    centers = (np.arange(GRID) + 0.5) / GRID
    cx, cy = np.meshgrid(centers, centers)
    obj = np.zeros((GRID, GRID), np.float32)
    sides = np.zeros((GRID, GRID, 4), np.float32)
    for x1, y1, x2, y2 in sorted(boxes, key=lambda b: -(b[2] - b[0]) * (b[3] - b[1])):
        bx, by, w, h = (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1
        inside = (np.abs(cx - bx) <= 0.25 * w) & (np.abs(cy - by) <= 0.25 * h)
        nearest = np.unravel_index(np.argmin((cx - bx) ** 2 + (cy - by) ** 2), cx.shape)
        inside[nearest] = True                      # a small box still gets its center patch
        obj[inside] = 1.0
        sides[inside] = np.stack([cx - x1, cy - y1, x2 - cx, y2 - cy], axis=-1)[inside]
    return obj, np.clip(sides, 0.0, 1.0)


def build_head(dim, width=128):
    import torch

    class Head(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = torch.nn.LayerNorm(dim)
            self.net = torch.nn.Sequential(torch.nn.Conv2d(dim, width, 3, padding=1), torch.nn.ReLU(),
                                           torch.nn.Conv2d(width, 5, 1))

        def forward(self, tokens):                  # (n, 14, 14, d) -> (n, 14, 14, 5): score logit + 4 side logits
            return self.net(self.norm(tokens).permute(0, 3, 1, 2)).permute(0, 2, 3, 1)

    return Head()


def train_head(tokens, boxes_per_photo, epochs=80, batch_size=64, lr=1e-3, seed=66):
    # tokens: (n, 14, 14, d) of the training photos; boxes_per_photo: their hand boxes, same order
    import torch
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    targets = [head_targets(boxes) for boxes in boxes_per_photo]
    x = torch.from_numpy(tokens).to(device)
    obj = torch.from_numpy(np.stack([t[0] for t in targets])).to(device)
    sides = torch.from_numpy(np.stack([t[1] for t in targets])).to(device)
    head = build_head(tokens.shape[-1]).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    positive_share = float(obj.mean())
    weight = torch.tensor((1 - positive_share) / max(positive_share, 1e-6), device=device)
    print(f"    head: {sum(p.numel() for p in head.parameters()) / 1e3:.0f} k parameters, {len(x)} photos, "
          f"{positive_share:.1%} of patches positive, {epochs} epochs, {device}", flush=True)
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        order, total = torch.randperm(len(x), device=device), 0.0
        for start in range(0, len(x), batch_size):
            rows = order[start:start + batch_size]
            out = head(x[rows])
            score_loss = torch.nn.functional.binary_cross_entropy_with_logits(out[..., 0], obj[rows], pos_weight=weight)
            at = obj[rows] > 0
            side_loss = torch.nn.functional.l1_loss(torch.sigmoid(out[..., 1:])[at], sides[rows][at])
            loss = score_loss + 5 * side_loss
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(rows)
        if epoch % 10 == 0 or epoch == epochs:
            print(f"    epoch {epoch}/{epochs}  loss {total / len(x):.3f}  ({time.time() - t0:.0f} s)", flush=True)
    return head.eval()


def head_boxes(head, tokens, score_thresh=0.05, iou_thresh=0.5, max_boxes=20):
    # tokens: (n, 14, 14, d) -> one prediction list per photo
    import torch
    device = next(head.parameters()).device
    centers = (np.arange(GRID) + 0.5) / GRID
    cx, cy = (v.reshape(-1) for v in np.meshgrid(centers, centers))
    out = []
    with torch.inference_mode():
        for start in range(0, len(tokens), 64):
            raw = head(torch.from_numpy(tokens[start:start + 64]).to(device))
            scores = torch.sigmoid(raw[..., 0]).reshape(len(raw), -1).cpu().numpy()
            sides = torch.sigmoid(raw[..., 1:]).reshape(len(raw), -1, 4).cpu().numpy()
            for s, d in zip(scores, sides):
                boxes = np.clip(np.stack([cx - d[:, 0], cy - d[:, 1], cx + d[:, 2], cy + d[:, 3]], axis=1), 0.0, 1.0)
                small = np.minimum(boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1])
                rows = np.flatnonzero((s >= score_thresh) & (small >= ldt.MIN_SIDE))
                kept = [rows[i] for i in ldt.nms(boxes[rows], s[rows], iou_thresh)][:max_boxes] if rows.size else []
                out.append([[float(s[i]), *(float(v) for v in boxes[i])] for i in kept])
    return out


def save_head(head, model_key):
    import torch
    path = lc.WEIGHTS_DIR / f"patch_head_{model_key}.pt"
    torch.save(head.state_dict(), path)
    arrays = {name: value.detach().cpu().numpy() for name, value in head.state_dict().items()}
    np.savez(head_file(model_key), **arrays)
    print(f"    head saved: {path.name} and {head_file(model_key).name} ({path.stat().st_size / 1e6:.2f} MB)")
    return path


# ----- On the Pi: the same two boxers without PyTorch -----

def head_file(model_key):
    return lc.WEIGHTS_DIR / f"patch_head_{model_key}.npz"       # the head's weights as plain arrays


def patches_file(model_key):
    return lc.WEIGHTS_DIR / f"{model_key}-patches.tflite"


def export_patches(model_key, recompute=False):
    # The unpruned extractor, converted with two outputs: (embedding, what the last block returns).
    # Conversion environment (litert-torch). The hook's output becomes a second output of the traced model.
    import torch
    import leaf_vit as lv
    model = lv.MODELS[model_key]["load"]().eval()
    _, blocks = lv.transformer_blocks(model)
    grabbed = []
    blocks[-1].register_forward_hook(
        lambda module, inputs, output: grabbed.append(output[0] if isinstance(output, (tuple, list)) else output))

    class WithPatches(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = model

        def forward(self, x):
            grabbed.clear()
            return self.model(x), grabbed[-1]

    def build(tmp):
        import litert_torch
        litert_torch.convert(WithPatches().eval(), (torch.randn(1, 3, 224, 224),)).export(str(tmp))

    made = not patches_file(model_key).exists() or recompute
    path = lc.cached_file(patches_file(model_key), build, recompute)
    print(f"    {path.name} {'written' if made else 'exists, kept'} ({path.stat().st_size / 1e6:.1f} MB)")
    return path


def split_outputs(outputs):
    # The two outputs of a *-patches.tflite, in any order -> (embedding (d,), patch vectors (14, 14, d2))
    tokens = max(outputs, key=lambda a: a.size)
    emb = min(outputs, key=lambda a: a.size).reshape(-1)
    tokens = tokens.reshape(-1, tokens.shape[-1])               # one row per token, whatever the layout
    return emb, tokens[-GRID * GRID:].reshape(GRID, GRID, -1)


def numpy_head_scores(head, tokens):
    # head: the arrays of patch_head_<model>.npz; tokens: (14, 14, d) -> (score (196,), sides (196, 4))
    x = tokens.astype(np.float32)
    x = (x - x.mean(axis=-1, keepdims=True)) / np.sqrt(x.var(axis=-1, keepdims=True) + 1e-5)
    x = x * head["norm.weight"] + head["norm.bias"]
    padded = np.pad(x, ((1, 1), (1, 1), (0, 0)))
    weight = head["net.0.weight"]                               # (width, d, 3, 3)
    hidden = np.zeros((GRID, GRID, weight.shape[0]), np.float32) + head["net.0.bias"]
    for i in range(3):
        for j in range(3):
            hidden += padded[i:i + GRID, j:j + GRID] @ weight[:, :, i, j].T
    out = np.maximum(hidden, 0) @ head["net.2.weight"][:, :, 0, 0].T + head["net.2.bias"]
    out = 1 / (1 + np.exp(-out.reshape(GRID * GRID, 5)))
    return out[:, 0], out[:, 1:]


def numpy_head_boxes(head, tokens, score_thresh=0.05, iou_thresh=0.5, max_boxes=20):
    # Same rule as head_boxes, for one photo
    centers = (np.arange(GRID) + 0.5) / GRID
    cx, cy = (v.reshape(-1) for v in np.meshgrid(centers, centers))
    s, d = numpy_head_scores(head, tokens)
    boxes = np.clip(np.stack([cx - d[:, 0], cy - d[:, 1], cx + d[:, 2], cy + d[:, 3]], axis=1), 0.0, 1.0)
    small = np.minimum(boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1])
    rows = np.flatnonzero((s >= score_thresh) & (small >= ldt.MIN_SIDE))
    kept = [rows[i] for i in ldt.nms(boxes[rows], s[rows], iou_thresh)][:max_boxes] if rows.size else []
    return [[float(s[i]), *(float(v) for v in boxes[i])] for i in kept]
