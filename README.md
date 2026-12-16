# 🌿 LEAF: Light Edge Authenticated Flora

Open-set re-identification of individual plants on edge devices. CS 528 (Embedded ML) final project, Colorado State University, Fall 2026.

LEAF enrolls each plant ("member") from a few gallery photos, embeds a query photo with a pretrained feature extractor, and returns the five closest members. Four extractors (BioCLIP, Pl@ntNet, EfficientNet-B0, MobileNetV3-Small) are compared on 1,291 labeled photos of 91 garden and house plants, then pruned, quantized, converted to LiteRT and measured on a Raspberry Pi 5 and a Compute Module 5.

🌱 On the device, with 60 members and one photo per identification:

- Rank-5 accuracy runs from 0.83 (MobileNetV3-Small, 20 ms, 3.7 MB) to 0.89 (Pl@ntNet, dynamic range quantization, 63 ms, 23 MB).
- A second photo helps more than a larger model: MobileNetV3-Small with two photos reaches 0.89 in 38 ms.
- Telling an unenrolled plant from the members remains unsolved (AUROC 0.60 to 0.67).

## 🪴 Where things are

| Folder | What is in it |
|---|---|
| [`docs/`](docs/) | 📄 The [final report](docs/2026-ljg-final-report.pdf), the [milestone report](docs/2026-ljg-project-milestone-report.pdf), the proposal and the slides. LaTeX sources and plots are in [`docs/tex/`](docs/tex/). |
| [`example/`](example/) | 🌻 Start here. The whole pipeline in seven files, with a walkthrough notebook. See its [README](example/README.md). |
| [`notebooks/`](notebooks/) | 🍃 The original work, in order: notebooks `01` to `17` and the `leaf_*.py` modules they share. Superseded ones are in [`retired/`](notebooks/retired/). |
| [`util/`](util/) | 🌾 Command-line tools: cropping, labeling tasks, model conversion, and packing, running and collecting the Pi benchmarks. |
| [`scripts/`](scripts/) | 🌵 Shell scripts for syncing with the GPU server and the Pis, plus setup notes for the [Jupyter kernel](scripts/helena-kernel-setup.md) and [Label Studio](scripts/labelstudio-setup.md). |
| [`results/`](results/) | 🍀 Collected on-device measurements: [tables](results/pi/collected/) and [power meter readings](results/pi/meter/). |

## 🌱 Runs on the device

Three kinds of run, all on the Raspberry Pi 5 and the Compute Module 5 through `scripts/pi_bench.sh`:

| Run | Packed by | What it measures |
|---|---|---|
| 🌿 `main` on `data/pi/<model>/` | `util/pi_pack.py` | The curated gallery, all 28 model variants: 60 members, single-member photos. Accuracy, time, memory, power. |
| 🌳 `main` on `data/pi/<model>+crops/` | `util/pi_pack.py --crops` | The full gallery, 16 of the variants: all 91 members, enrolled from single-member photos and hand-box crops. |
| 🐞 `mixed` on `data/pi_mixed/<model>/` | `util/pi_pack_mixed.py` | Crowded photos: finding the plants on the device (tiles, patch boxers, Faster R-CNN) before identifying them. |

The patch boxers add no second network: they read the patch vectors of the Pl@ntNet or BioCLIP extractor that is already loaded (`notebooks/leaf_patches.py`, graded by `util/patch_boxes.py`).

## 🌳 Not in the repository

Photos, crops, embedding caches and model weights (`data/`, `img_processing/`, `weights/`) are not tracked. The example pipeline rebuilds its models and bundles from a photo folder.

## 🌼 Setup

- `requirements.txt`: the notebook environment.
- `requirements-torch.txt`, `requirements-convert.txt`: the PyTorch and LiteRT conversion environments.
- `example/requirements.txt`: all the example needs.
- The sync scripts read logins and remote folders from `scripts/local.env`; copy `scripts/local.env.example` to start.
