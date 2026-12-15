# YOLOv4 through LiteRT: letterbox, decode, NMS, and an embedding pooled from one of YOLO's feature maps.
# Retired 2026-12-13: no YOLOv4 .tflite was ever converted (see notebooks/retired/README.md). Kept because
# 05, 07 and 08 still check YOLO_PATH and skip the yolo cropper when the file is missing.
import time

import numpy as np
from PIL import Image

import leaf_cache as lc
import leaf_litert as ll

YOLO_PATH = lc.WEIGHTS_DIR / "yolov4-416.tflite"   # never created


def letterbox(img, size):
    # Fit the whole image in a size x size square, keep the aspect ratio, pad with gray
    w, h = img.size
    scale = min(size / w, size / h)
    nw, nh = round(w * scale), round(h * scale)
    pad_x, pad_y = (size - nw) // 2, (size - nh) // 2
    canvas = Image.new("RGB", (size, size), (128, 128, 128))
    canvas.paste(img.resize((nw, nh), Image.Resampling.BILINEAR), (pad_x, pad_y))
    return canvas, scale, pad_x, pad_y


def unletterbox(boxes, scale, pad_x, pad_y, size):
    # boxes are (x1, y1, x2, y2) in the square; size is the original (w, h)
    w, h = size
    out = (boxes - np.array([pad_x, pad_y, pad_x, pad_y])) / scale
    return np.clip(out, 0, np.array([w, h, w, h]))


def decode(outputs, score_thresh):
    # ASSUMED layout (check with leaf_litert.describe):
    #   boxes (1, N, 4) = (cx, cy, w, h) in input pixels, scores (1, N, num_classes)
    boxes = next(o for o in outputs if o.shape[-1] == 4)[0]
    scores = next(o for o in outputs if o.shape[-1] != 4)[0]
    cls = scores.argmax(axis=1)
    conf = scores.max(axis=1)
    keep = conf >= score_thresh
    cx, cy, w, h = boxes[keep].T
    xyxy = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
    return xyxy, conf[keep], cls[keep]


def iou(box, boxes):
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = (box[2] - box[0]) * (box[3] - box[1])
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / (area + areas - inter + 1e-9)


def nms(boxes, scores, iou_thresh):
    # Greedy, class-agnostic: keep the best box, drop what overlaps it too much, repeat
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i, rest = order[0], order[1:]
        keep.append(i)
        order = rest[iou(boxes[i], boxes[rest]) < iou_thresh]
    return np.array(keep, dtype=int)


def roi_embed(fmap, box, input_size):
    # fmap is (h, w, c); box is (x1, y1, x2, y2) in the letterboxed square. Mean over the covered cells, unit length.
    h, w, _ = fmap.shape
    x1, y1, x2, y2 = np.asarray(box) / input_size
    c1 = min(max(int(np.floor(x1 * w)), 0), w - 1)
    r1 = min(max(int(np.floor(y1 * h)), 0), h - 1)
    c2 = min(max(int(np.ceil(x2 * w)), c1 + 1), w)      # at least one cell wide
    r2 = min(max(int(np.ceil(y2 * h)), r1 + 1), h)
    v = fmap[r1:r2, c1:c2].mean(axis=(0, 1))
    return v / (np.linalg.norm(v) + 1e-9)


def lazy_detector(**kwargs):
    # detect(img) -> best box, for leaf_pipeline.cached_boxes. The model is loaded on the first image that
    # actually needs detecting, so a fully cached run never loads YOLO.
    state = {}

    def best_box(img):
        if "yolo" not in state:
            state["yolo"] = YoloLiteRT(**kwargs)
        return state["yolo"].best_box(img)

    return best_box


class YoloLiteRT:
    """YOLO .tflite wrapper: detect() for boxes, embed() for an embedding from one feature map."""

    def __init__(self, model_path=YOLO_PATH, input_size=416, score_thresh=0.25, iou_thresh=0.45,
                 keep_classes=None, num_threads=4, feature_tensor=None):
        self.input_size = input_size
        self.score_thresh = score_thresh
        self.iou_thresh = iou_thresh
        self.keep_classes = keep_classes        # None = any COCO class; e.g. [58] for potted plant (check the index)
        self.feature_tensor = feature_tensor
        self.interp = ll.load_interpreter(model_path, num_threads, keep_tensors=feature_tensor is not None)
        self.inp = self.interp.get_input_details()[0]
        self.tensors = {d["index"]: d for d in self.interp.get_tensor_details()}

    def feature_candidates(self):
        # 4-D tensors (1, h, w, c) on one of the three YOLO grids: candidates for feature_tensor.
        # Only meaningful if the model was loaded with a feature_tensor set (any index), i.e. tensors kept.
        grids = (self.input_size // 8, self.input_size // 16, self.input_size // 32)
        return [(d["index"], tuple(d["shape"]), d["name"]) for d in self.tensors.values()
                if len(d["shape"]) == 4 and d["shape"][1] == d["shape"][2] and d["shape"][1] in grids]

    def detect(self, img):
        canvas, scale, pad_x, pad_y = letterbox(img, self.input_size)
        x = ll.quantize_input(np.asarray(canvas, dtype=np.float32)[None] / 255.0, self.inp)
        t0 = time.perf_counter()
        outputs = ll.invoke(self.interp, x)
        ms = (time.perf_counter() - t0) * 1000

        boxes, conf, cls = decode(outputs, self.score_thresh)
        if self.keep_classes is not None:
            m = np.isin(cls, self.keep_classes)
            boxes, conf, cls = boxes[m], conf[m], cls[m]
        k = nms(boxes, conf, self.iou_thresh)
        boxes, conf, cls = boxes[k], conf[k], cls[k]
        return {
            "boxes_in": boxes,                                              # in the letterboxed square
            "boxes": unletterbox(boxes, scale, pad_x, pad_y, img.size),     # in the image that was passed in
            "conf": conf, "cls": cls, "ms": ms,
        }

    def best_box(self, img):
        # [x1, y1, x2, y2] of the most confident detection in image pixels, or None. JSON-friendly for the box cache.
        det = self.detect(img)
        if not len(det["conf"]):
            return None
        return [float(v) for v in det["boxes"][det["conf"].argmax()]]

    def embed(self, img):
        # One forward pass: boxes from the outputs, embedding from the chosen intermediate tensor.
        # Most confident box, or the whole square when nothing is detected.
        if self.feature_tensor is None:
            raise ValueError("feature_tensor is not set")
        det = self.detect(img)
        idx = self.feature_tensor
        fmap = ll.dequant(self.interp.get_tensor(idx), self.tensors[idx])[0]
        if len(det["conf"]):
            box = det["boxes_in"][det["conf"].argmax()]
        else:
            box = np.array([0, 0, self.input_size, self.input_size])
        return roi_embed(fmap, box, self.input_size)
