# GinJinn2's detector (Detectron2 Faster R-CNN, ResNet-50 + FPN) split so LiteRT can run it:
#   backbone .tflite   photo -> feature maps p2..p5, and on p2..p6 a score and a box shift per anchor
#   head .tflite       7 x 7 features of a batch of proposals -> class scores and box shifts
# Everything between and after (anchors, overlap removal, cutting features out) is numpy, in this file.
# torch is needed only by build_parts(), on the desktop. Written 2026-12-15, not run yet.
from math import log, sqrt

import numpy as np
from PIL import Image

import leaf_detect as ldt
import leaf_litert as ll

# Detectron2's defaults for faster_rcnn_R_50_FPN: the converter writes them to ginjinn.json, the device reads that
DEFAULTS = {
    "side": 1088, "short": 800, "batch": 100, "mean_bgr": [103.530, 116.280, 123.675],
    "sizes": [32, 64, 128, 256, 512], "ratios": [0.5, 1.0, 2.0], "strides": [4, 8, 16, 32, 64],
    "pre_nms": 1000, "post_nms": 1000, "rpn_nms": 0.7, "score": 0.05, "nms": 0.5, "detections": 100, "samples": 2,
}
CLAMP = log(1000 / 16)          # largest box growth a shift may ask for
POOL = 7                        # the head reads POOL x POOL features per proposal
LEVELS = (2, 3, 4, 5)           # feature maps the head reads from (p6 only makes proposals)


# ----- Desktop: the two parts as PyTorch modules, weights from GinJinn2's checkpoint -----

def build_parts(state, stride_in_1x1=True):
    """state: the checkpoint's "model" dict -> (backbone part, head part, report of the weight load)."""
    import torch
    import torch.nn.functional as F
    from torch import nn

    class FrozenBN(nn.Module):
        def __init__(self, n):
            super().__init__()
            for name, value in (("weight", torch.ones(n)), ("bias", torch.zeros(n)),
                                ("running_mean", torch.zeros(n)), ("running_var", torch.ones(n))):
                self.register_buffer(name, value)

        def forward(self, x):
            scale = self.weight * (self.running_var + 1e-5).rsqrt()
            shift = self.bias - self.running_mean * scale
            return x * scale.reshape(1, -1, 1, 1) + shift.reshape(1, -1, 1, 1)

    class ConvBN(nn.Conv2d):                    # Detectron2 keeps the norm inside the conv: conv1.norm.weight
        def __init__(self, cin, cout, k, stride=1, padding=0):
            super().__init__(cin, cout, k, stride, padding, bias=False)
            self.norm = FrozenBN(cout)

        def forward(self, x):
            return self.norm(super().forward(x))

    class Block(nn.Module):
        def __init__(self, cin, mid, cout, stride):
            super().__init__()
            first, second = (stride, 1) if stride_in_1x1 else (1, stride)
            self.shortcut = ConvBN(cin, cout, 1, stride) if cin != cout else None
            self.conv1 = ConvBN(cin, mid, 1, first)
            self.conv2 = ConvBN(mid, mid, 3, second, 1)
            self.conv3 = ConvBN(mid, cout, 1)

        def forward(self, x):
            out = self.conv3(F.relu(self.conv2(F.relu(self.conv1(x)))))
            return F.relu(out + (x if self.shortcut is None else self.shortcut(x)))

    def stage(cin, mid, cout, blocks, stride):
        return nn.Sequential(*[Block(cin if i == 0 else cout, mid, cout, stride if i == 0 else 1) for i in range(blocks)])

    class Stem(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = ConvBN(3, 64, 7, 2, 3)

        def forward(self, x):
            return F.max_pool2d(F.relu(self.conv1(x)), 3, 2, 1)

    class Net(nn.Module):                       # attribute names follow the checkpoint's keys
        def __init__(self):
            super().__init__()
            self.backbone = nn.Module()
            up = self.backbone.bottom_up = nn.Module()
            up.stem = Stem()
            up.res2, up.res3 = stage(64, 64, 256, 3, 1), stage(256, 128, 512, 4, 2)
            up.res4, up.res5 = stage(512, 256, 1024, 6, 2), stage(1024, 512, 2048, 3, 2)
            for level, cin in zip(LEVELS, (256, 512, 1024, 2048)):
                setattr(self.backbone, f"fpn_lateral{level}", nn.Conv2d(cin, 256, 1))
                setattr(self.backbone, f"fpn_output{level}", nn.Conv2d(256, 256, 3, padding=1))
            self.proposal_generator = nn.Module()
            rpn = self.proposal_generator.rpn_head = nn.Module()
            rpn.conv = nn.Conv2d(256, 256, 3, padding=1)
            anchors = state["proposal_generator.rpn_head.objectness_logits.weight"].shape[0]
            rpn.objectness_logits, rpn.anchor_deltas = nn.Conv2d(256, anchors, 1), nn.Conv2d(256, anchors * 4, 1)
            self.roi_heads = nn.Module()
            head = self.roi_heads.box_head = nn.Module()
            head.fc1, head.fc2 = nn.Linear(256 * POOL * POOL, 1024), nn.Linear(1024, 1024)
            predictor = self.roi_heads.box_predictor = nn.Module()
            outputs = state["roi_heads.box_predictor.cls_score.weight"].shape[0]
            boxes = state["roi_heads.box_predictor.bbox_pred.weight"].shape[0]
            predictor.cls_score, predictor.bbox_pred = nn.Linear(1024, outputs), nn.Linear(1024, boxes)

    net = Net()
    tensors = {k: torch.as_tensor(v) for k, v in state.items()}
    result = net.load_state_dict(tensors, strict=False)
    report = {"missing": list(result.missing_keys), "unused": list(result.unexpected_keys),
              "classes": net.roi_heads.box_predictor.cls_score.out_features - 1,
              "anchors_per_cell": net.proposal_generator.rpn_head.objectness_logits.out_channels}

    class BackbonePart(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = net

        def forward(self, x):                   # (1, 3, S, S), BGR minus the mean, zero padded
            b, up = self.net.backbone, self.net.backbone.bottom_up
            c2 = up.res2(up.stem(x))
            c3 = up.res3(c2)
            c4 = up.res4(c3)
            c5 = up.res5(c4)
            inner = b.fpn_lateral5(c5)
            maps = [b.fpn_output5(inner)]
            for level, c in ((4, c4), (3, c3), (2, c2)):
                inner = getattr(b, f"fpn_lateral{level}")(c) + F.interpolate(inner, scale_factor=2.0, mode="nearest")
                maps.insert(0, getattr(b, f"fpn_output{level}")(inner))
            rpn = self.net.proposal_generator.rpn_head
            scores, shifts = [], []
            for feature in maps + [F.max_pool2d(maps[-1], 1, 2)]:       # p2..p5, then p6
                hidden = F.relu(rpn.conv(feature))
                scores.append(rpn.objectness_logits(hidden))
                shifts.append(rpn.anchor_deltas(hidden))
            return (*maps, *scores, *shifts)

    class HeadPart(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = net

        def forward(self, x):                   # (batch, 256, 7, 7)
            head, predictor = self.net.roi_heads.box_head, self.net.roi_heads.box_predictor
            hidden = F.relu(head.fc2(F.relu(head.fc1(x.flatten(1)))))
            return predictor.cls_score(hidden), predictor.bbox_pred(hidden)

    return BackbonePart().eval(), HeadPart().eval(), report


# ----- Device: numpy between the two LiteRT parts -----

def cell_anchors(size, ratios):
    out = []
    for ratio in ratios:
        w = sqrt(size * size / ratio)
        h = ratio * w
        out.append([-w / 2, -h / 2, w / 2, h / 2])
    return np.array(out, np.float32)


def grid_anchors(size, ratios, stride, h, w):
    # every cell x every shape, in the order the score map is flattened: row, column, shape
    ys, xs = np.meshgrid(np.arange(h) * stride, np.arange(w) * stride, indexing="ij")
    corner = np.stack([xs, ys, xs, ys], -1).reshape(-1, 1, 4).astype(np.float32)
    return (corner + cell_anchors(size, ratios)[None]).reshape(-1, 4)


def shift_boxes(boxes, shifts, weights):
    w, h = boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]
    cx, cy = boxes[:, 0] + 0.5 * w, boxes[:, 1] + 0.5 * h
    ncx, ncy = shifts[:, 0] / weights[0] * w + cx, shifts[:, 1] / weights[1] * h + cy
    nw = np.exp(np.minimum(shifts[:, 2] / weights[2], CLAMP)) * w
    nh = np.exp(np.minimum(shifts[:, 3] / weights[3], CLAMP)) * h
    return np.stack([ncx - 0.5 * nw, ncy - 0.5 * nh, ncx + 0.5 * nw, ncy + 0.5 * nh], 1)


def clip_boxes(boxes, width, height):
    boxes[:, 0::2] = np.clip(boxes[:, 0::2], 0, width)
    boxes[:, 1::2] = np.clip(boxes[:, 1::2], 0, height)
    return boxes


def proposals(scores, shifts, width, height, cfg):
    # per level: the best pre_nms anchors, shifted, clipped, overlaps removed; then the best post_nms overall
    kept_boxes, kept_scores = [], []
    for level, (score, shift) in enumerate(zip(scores, shifts)):
        shapes, h, w = score.shape[1:]
        flat = score[0].transpose(1, 2, 0).reshape(-1)
        delta = shift[0].reshape(shapes, 4, h, w).transpose(2, 3, 0, 1).reshape(-1, 4)
        best = np.argsort(-flat)[:cfg["pre_nms"]]
        anchors = grid_anchors(cfg["sizes"][level], cfg["ratios"], cfg["strides"][level], h, w)
        boxes = clip_boxes(shift_boxes(anchors[best], delta[best], (1, 1, 1, 1)), width, height)
        real = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
        boxes, level_scores = boxes[real], flat[best][real]
        keep = ldt.nms(boxes, level_scores, cfg["rpn_nms"])
        kept_boxes.append(boxes[keep])
        kept_scores.append(level_scores[keep])
    boxes, all_scores = np.concatenate(kept_boxes), np.concatenate(kept_scores)
    return boxes[np.argsort(-all_scores)[:cfg["post_nms"]]]


def axis_samples(start, end, limit, samples):
    # sample positions along one axis for every box -> low index, high index, weight of the high one, inside?
    step = (end - start) / POOL
    offsets = (np.arange(POOL)[:, None] + (np.arange(samples)[None] + 0.5) / samples).reshape(-1)
    at = start[:, None] + offsets[None] * step[:, None]
    inside = (at >= -1) & (at <= limit)
    at = np.clip(at, 0, limit - 1)
    low = np.floor(at).astype(np.int64)
    high = np.minimum(low + 1, limit - 1)
    return low, high, (at - low).astype(np.float32), inside


def roi_align(maps, boxes, cfg, chunk=128):
    # boxes (n, 4) in input pixels -> (n, 256, 7, 7): each box read from the map that fits its size
    samples = cfg["samples"]
    size = np.sqrt((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]))
    level = np.clip(np.floor(4 + np.log2(size / 224 + 1e-8)), LEVELS[0], LEVELS[-1]).astype(int)
    out = np.zeros((len(boxes), maps[0].shape[1], POOL, POOL), np.float32)
    for index, wanted in enumerate(LEVELS):
        rows = np.flatnonzero(level == wanted)
        feature = maps[index][0]                                    # (256, H, W)
        scale = 1.0 / cfg["strides"][index]
        for start in range(0, len(rows), chunk):
            part = rows[start:start + chunk]
            box = boxes[part] * scale - 0.5
            xl, xh, xw, x_in = axis_samples(box[:, 0], box[:, 2], feature.shape[2], samples)
            yl, yh, yw, y_in = axis_samples(box[:, 1], box[:, 3], feature.shape[1], samples)
            take = lambda ys, xs: feature[:, ys[:, :, None], xs[:, None, :]]        # noqa: E731  -> (256, n, 7s, 7s)
            wy, wx = yw[None, :, :, None], xw[None, :, None, :]
            value = (take(yl, xl) * (1 - wy) * (1 - wx) + take(yl, xh) * (1 - wy) * wx
                     + take(yh, xl) * wy * (1 - wx) + take(yh, xh) * wy * wx)
            value = value * (y_in[None, :, :, None] & x_in[None, :, None, :])
            value = value.reshape(value.shape[0], len(part), POOL, samples, POOL, samples).mean(axis=(3, 5))
            out[part] = value.transpose(1, 0, 2, 3)
    return out


def split_outputs(outputs):
    # the backbone part's 14 outputs, told apart by channel count and map size -> maps, scores, shifts (fine to coarse)
    by_channels = {}
    for tensor in outputs:
        by_channels.setdefault(tensor.shape[1], []).append(tensor)
    counts = sorted(by_channels)
    if len(counts) != 3 or [len(by_channels[c]) for c in counts] != [5, 5, 4]:
        raise SystemExit(f"backbone outputs not as expected: {[t.shape for t in outputs]}")
    fine_first = lambda tensors: sorted(tensors, key=lambda t: -t.shape[2])      # noqa: E731
    return fine_first(by_channels[counts[2]]), fine_first(by_channels[counts[0]]), fine_first(by_channels[counts[1]])


class LiteRTGinjinn:
    """photo (PIL image) -> ([score, x1, y1, x2, y2] best first, as shares of the photo; ms per step)."""

    STEPS = ("prep", "backbone", "proposals", "cut", "head", "pick")

    def __init__(self, backbone, head, cfg, num_threads=4):
        self.cfg = {**DEFAULTS, **cfg}
        self.backbone = ll.load_interpreter(backbone, num_threads)
        self.head = ll.load_interpreter(head, num_threads)
        self.side = int(self.backbone.get_input_details()[0]["shape"][2])
        self.batch = int(self.head.get_input_details()[0]["shape"][0])

    def prepare(self, img):
        W, H = img.size
        scale = min(self.cfg["short"] / min(W, H), self.side / max(W, H))
        w, h = round(W * scale), round(H * scale)
        pixels = np.asarray(img.convert("RGB").resize((w, h), Image.Resampling.BILINEAR), np.float32)[:, :, ::-1]
        x = np.zeros((1, 3, self.side, self.side), np.float32)         # zero = the mean, as Detectron2 pads
        x[0, :, :h, :w] = (pixels - np.array(self.cfg["mean_bgr"], np.float32)).transpose(2, 0, 1)
        return x, scale, w, h

    def __call__(self, img, score_thresh=None, max_boxes=None, post_nms=None):
        import time
        cfg = {**self.cfg, **({"post_nms": post_nms} if post_nms else {})}
        ms, clock = {}, time.perf_counter()

        def lap(step):
            nonlocal clock
            now = time.perf_counter()
            ms[step] = (now - clock) * 1000
            clock = now

        x, scale, w, h = self.prepare(img)
        lap("prep")
        maps, scores, shifts = split_outputs(ll.invoke(self.backbone, x))
        lap("backbone")
        boxes = proposals(scores, shifts, w, h, cfg)
        lap("proposals")
        features = roi_align(maps, boxes, cfg)
        lap("cut")
        logits, deltas = [], []
        for start in range(0, len(boxes), self.batch):
            part = features[start:start + self.batch]
            padded = np.zeros((self.batch, *part.shape[1:]), np.float32)
            padded[:len(part)] = part
            a, b = ll.invoke(self.head, padded)
            cls, box = (a, b) if a.shape[1] < b.shape[1] else (b, a)     # scores: the narrower output
            logits.append(cls[:len(part)])
            deltas.append(box[:len(part)])
        lap("head")
        preds = []
        if len(boxes):
            logits, deltas = np.concatenate(logits), np.concatenate(deltas)
            prob = np.exp(logits - logits.max(1, keepdims=True))
            prob = prob[:, 0] / prob.sum(1)                             # class 0 = plant, the last one = background
            final = clip_boxes(shift_boxes(boxes, deltas[:, :4], (10, 10, 5, 5)), w, h)
            ok = (prob >= (cfg["score"] if score_thresh is None else score_thresh)) \
                & (final[:, 2] > final[:, 0]) & (final[:, 3] > final[:, 1])
            final, prob = final[ok], prob[ok]
            keep = ldt.nms(final, prob, cfg["nms"])[:max_boxes or cfg["detections"]]
            preds = [[float(prob[i]), *(float(v) for v in final[i] / np.array([w, h, w, h]))] for i in keep]
        lap("pick")
        return preds, ms, len(boxes)
