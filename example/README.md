# LEAF example: the pipeline in seven files

A compact, re-runnable version of the project's main path. The original work is 13 modules, 16 notebooks and
20 scripts

```
photo -> 1024 px copy -> .tflite model -> embedding -> compare with the gallery -> 5 candidates -> pick
```

| File | Runs on | Does |
|---|---|---|
| `leaf.py` | everywhere | catalogue, day split, model wrapper, gallery, the three scoring rules, accuracy |
| `1_convert.py` | desktop | `.tflite` files: float32, dynamic range, int8 |
| `2_pack.py` | desktop | model + gallery + test photos -> one bundle folder |
| `3_identify.py` | Pi or desktop | run a bundle: candidates, pick, ms per stage, demo pictures |
| `4_bench.sh` | Pi | sessions (smoke, main, threads, demo) with idle gaps, cooling, a 2 s stats sampler |
| `5_collect.py` | desktop | runs -> tables, trade-off plot |
| `walkthrough.ipynb` | desktop | the method and its math, with outputs; uses only `leaf.py` |

Everything written goes to `out/` (git-ignored). `LEAF_OUT` moves it; `LEAF_PHOTOS` or `--photos` names the photo folder
(default: `../data/labeled`, else `../img_processing/full`).

## Quick start

```bash
python -m venv venv && venv/bin/pip install -r requirements.txt
venv/bin/python 2_pack.py ../weights/mobilenet_v3_small.tflite     # an existing model; first run copies 465 photos (2-3 min)
venv/bin/python 3_identify.py out/bundles/mobilenet_v3_small       # expect Rank-5 0.833, Rank-1 0.621
PYTHON=venv/bin/python ./4_bench.sh demo out/bundles/mobilenet_v3_small 3
```

## The whole path

```bash
# desktop: models, then bundles
python 1_convert.py keras all                    # needs tensorflow, keras
python 1_convert.py vit bioclip plantnet         # its own environment: see requirements.txt
for m in out/weights/*.tflite; do python 2_pack.py "$m"; done

# to the Pi (photo copies and embeddings stay behind)
rsync -av --progress ./ pi:leaf_example/ --exclude out/cache --exclude out/weights

# on the Pi
./4_bench.sh smoke
./4_bench.sh main --gap 20 --cool 55             # all photos, 3 runs per model; film the USB meter next to the screen
./4_bench.sh threads

# back on the desktop
rsync -av --progress pi:leaf_example/out/results/ out/results/pi5/
python 5_collect.py                              # out/collected/models.md, models.csv, shots.csv, pareto.png
```

Power: the script samples the Pi's own power chip, which reads 20-30% below a USB meter. For the reported figure,
type the meter's watts in with `--meter`, or fill the `idle_w` / `run_w` columns of `sessions.csv` afterwards.

## What a run measures

- Per photo, each timed with `time.perf_counter`: decode, resize + normalize, model, match. 3 warm-up calls first.
- Accuracy: rank of the true member among all enrolled members. Rank-5 first (the device shows five candidates).
- Every run also scores all three rules with 1, 2 and 3 photos per identification, from the same embeddings.
- Peak memory (`ru_maxrss`), CPU temperature, throttle flags, model checksum, package versions: in `summary.json`.

## Checked on the laptop, 2026-12-14

| Check | Result |
|---|---|
| `3_identify.py` on the original bundle `../data/pi/mobilenet_v3_small` | same as the original run: 0.833 / 0.621; 2 photos 0.894, 3 photos 0.917 |
| `2_pack.py` from the raw photos | same counts (465 photos, 60 members, 333 enrolled, 132 queries) and the same nine accuracy numbers |
| `1_convert.py keras mobilenet_v3_small` | float32 3.7 MB, dyn 1.1 MB, int8 1.2 MB: sizes within 24 bytes of the originals; float32 scores the same |
| `4_bench.sh` smoke + main, `5_collect.py` | 12 runs, tables and plot written |
| `walkthrough.ipynb` | all cells run; EfficientNet-B0 0.856 / 0.621 and its int8 0.818 / 0.598 match the Pi |


Small differences to expect:
- Dynamic-range models score a photo or two differently between x86 and the Pi (Pl@ntNet dyn 0.886 here, 0.894 on the Pi; BioCLIP dyn 0.902 here, 0.894 there).
- A freshly converted dyn or int8 file is not bit-identical to the original (another TensorFlow version; int8 calibration here draws from 173 whole-photo train images, the original from 200 including crops).

## Left out (see the original notebooks)

| Topic | Original |
|---|---|
| Mixed photos, hand boxes, crops, learned boxers | `util/make_crops.py`, `06`, `09` |
| Trained head | `04`, `15` |
| Open set: hidden members, iNaturalist strangers | `10`, `14` |
| k-fold protocols, per-group breakdowns | `10` |
| Pruning: depth, magnitude, channels, ViT blocks + fine-tune | `12`, `13`, `16` |
| int8 for the transformers | `16` (it broke both) |

The Pi results in the report come from the original scripts (`util/pi_*.py`), not from this folder.
A bundle made by the original `util/pi_pack.py` runs here unchanged; results folders are laid out differently.
