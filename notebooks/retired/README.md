# Retired notebooks

Kept for the record. Not synced to helena, not part of the results.

| Notebook | Plan | Why retired (2026-12-13) |
|---|---|---|
| `03_yolov4_litert_baseline` | YOLOv4 as generic detector, one of its feature maps as the embedding | Never run: no YOLOv4 `.tflite` was converted. The generic-model role went to plain CLIP and the ImageNet backbones; boxing went to hand boxes, Faster R-CNN and GinJinn2 (`09`, `06`). |
| `04_yolov4_post_training` | Small head trained on YOLO features | Never run (needed `03`). The head lives on in `04_trained_head`, on the five extractors. |

`leaf_yolo.py` (letterbox, decode, NMS, feature-map embedding) moved here too on 2026-12-13: nothing imports it any more.
