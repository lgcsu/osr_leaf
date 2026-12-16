# Device side of boxing and cropping: the crop rule, overlap removal, grading against hand boxes, and the
# existing Faster R-CNN run with PyTorch. numpy and pillow only, except the detector class (torch, torchvision).
#
# Every box is [x1, y1, x2, y2] as FRACTIONS of the image (0..1). A prediction is [score, x1, y1, x2, y2].
from math import ceil, floor
from pathlib import Path

import numpy as np
from PIL import Image

GRAY = (128, 128, 128)
MARGIN = 0.1                            # same margin as util/make_crops.py
MIN_SIDE = 0.01                         # boxes thinner than 1% of the image are dropped


# ----- Overlap removal -----

def nms(boxes, scores, iou_thresh):
    # Best box first; drop every later box that overlaps a kept one too much. -> kept rows, best first
    order = np.argsort(-scores)
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    keep = []
    while order.size:
        best, rest = order[0], order[1:]
        keep.append(int(best))
        w = np.minimum(boxes[best, 2], boxes[rest, 2]) - np.maximum(boxes[best, 0], boxes[rest, 0])
        h = np.minimum(boxes[best, 3], boxes[rest, 3]) - np.maximum(boxes[best, 1], boxes[rest, 1])
        inter = np.clip(w, 0, None) * np.clip(h, 0, None)
        overlap = inter / (area[best] + area[rest] - inter + 1e-12)
        order = rest[overlap <= iou_thresh]
    return keep


# ----- Crops -----

def pad_square(img):
    # Center on a gray square: nothing cut, nothing squashed
    side = max(img.size)
    out = Image.new("RGB", (side, side), GRAY)
    out.paste(img, ((side - img.width) // 2, (side - img.height) // 2))
    return out


def crop_box(img, box, margin=MARGIN):
    # Same rule as the hand crops: margin of the box's own size, then a gray square
    W, H = img.size
    x1, y1, x2, y2 = box
    mx, my = margin * (x2 - x1), margin * (y2 - y1)
    cut = img.crop((floor(max(0, x1 - mx) * W), floor(max(0, y1 - my) * H),
                    ceil(min(1, x2 + mx) * W), ceil(min(1, y2 + my) * H)))
    return pad_square(cut)


# ----- Grading against hand boxes (same rule as leaf_boxer.grade, for one photo) -----

def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def match(preds, truth, iou_thresh=0.5):
    # Predictions in score order; each claims the free hand box it overlaps most, if that is enough. -> matches
    free, matched = list(truth), 0
    for p in sorted(preds, reverse=True):
        if not free:
            break
        best = max(free, key=lambda t: iou(p[1:], t))
        if iou(p[1:], best) >= iou_thresh:
            matched += 1
            free.remove(best)
    return matched


# ----- The detector we already have: Faster R-CNN, in PyTorch -----

class TorchFrcnn:
    """photo (PIL image) -> [prediction, ...] best first, with the Faster R-CNN trained in 09_auto_boxes.

    Same model and weights as leaf_boxer (frcnn_plant.pth), run with PyTorch on the CPU: it has no LiteRT
    conversion. Needs torch and torchvision on the device.
    """

    def __init__(self, weights, num_threads=4):
        import torch
        from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn
        from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
        torch.set_num_threads(num_threads)
        self.torch = torch
        self.path = Path(weights)
        model = fasterrcnn_mobilenet_v3_large_fpn(weights=None, weights_backbone=None)
        model.roi_heads.box_predictor = FastRCNNPredictor(model.roi_heads.box_predictor.cls_score.in_features, 2)
        model.load_state_dict(torch.load(self.path, map_location="cpu"))
        self.model = model.eval()

    def __call__(self, img, score_thresh=0.5, max_boxes=20):
        from torchvision.transforms.functional import to_tensor
        W, H = img.size
        with self.torch.inference_mode():
            out = self.model([to_tensor(img.convert("RGB"))])[0]
        preds = [[float(s), x1 / W, y1 / H, x2 / W, y2 / H]
                 for s, (x1, y1, x2, y2) in zip(out["scores"].tolist(), out["boxes"].tolist()) if s >= score_thresh]
        return preds[:max_boxes]

    @property
    def size_mb(self):
        return self.path.stat().st_size / 1e6
