# osr_leaf on helena

Venv + Jupyter kernel + data for the `notebooks/` in this project. Same recipe as `code/lab5/helena-new-lab-setup.md`.

- Remote: `<user>@helena`
- Project folder on helena: `<project>` (absolute path; the real value is `HELENA_DIR` in `scripts/local.env`, with the login)
- Kernel name: `Python (osr_leaf)`
- Written 2026-11-14, updated 2026-12-11 (data steps, sizes). Still not run end to end: no notebook has been executed yet.

## Sizes (measured on the laptop, 2026-12-11)

| What | Files | Size |
|---|---|---|
| Labeled photo set, `img_processing/full` | 1,346 JPEG | 9.66 GB (9.0 GiB) |
| ... of which single-member (what the catalogue uses) | 465 | 3.22 GB |
| Code: `notebooks/` | 18 | 111 KB |

- Per area: out_east 3.7G, out_north 3.2G, out_south 1.5G, out_west 420M, in_east 288M, in_west 50M
- Per image: mean 7.2 MB, 1.6 to 13.2 MB. Frames are 12 MP (3024x4032) and 24 MP (4284x5712)
- 7 capture days, 2026-10-22 to 2026-11-20. 91 members

Disk to plan for on helena (the first row is measured, the rest are not):

- `data/labeled/`: 9.7 GB
- `data/processed/<tag>/`: one re-encoded copy of every staged image per variant. `ld.MAX_SIDE = None` keeps full resolution, so expect the same order as the single-member set (3.2 GB) per variant
- `data/processed/<tag>_aug/`: `N_AUG` (4) full-size copies of every training image on top of that
- The models resize to 224 or 416 px anyway, so setting `MAX_SIDE` (say 1024) in `01_preprocessing` cuts both of the above a lot and speeds up every later notebook. Treat full resolution as an experiment
- `venv/` with TensorFlow and PyTorch, plus `weights/`: several GB. Check free space in step 0

## helena as checked 2026-12-11

- Disk: 291G `/home`, 170G free
- GPU: RTX 3060, 12 GB, idle. Driver 550.163.01, CUDA 12.4
- Python 3.13.5 (system)
- `jupyter` is not on the login shell's PATH (`jupyter kernelspec list` fails there): find where the server runs from before step 4
- `data/labeled/`: 1,346 JPEGs, 9.1G. `venv/` exists from 2026-11-16; contents not checked yet
- GinJinn2: the documented example pins `cudatoolkit=10.1`, which is too old for an RTX 30-series (or A100) card: both need CUDA 11 or newer. The docs say to "insert your CUDA version", and the project's conda recipes include PyTorch 1.8 and 1.10 builds for CUDA 11.1, so use `cudatoolkit=11.1`. Not tried yet
- No driver update needed for this: driver 550 already supports CUDA up to 12.4 and runs older toolkits; conda's `cudatoolkit` is its own copy of the CUDA libraries

## 0. On helena: check the machine first

```bash
ssh <user>@helena
df -h ~                      # want 30 GB or more free
nvidia-smi                   # GPU, driver, and what is already using it
python3 --version
jupyter kernelspec list      # is osr_leaf already there?
ls <project> 2>/dev/null
```

## 1. Local: sync code and photos

```bash
scripts/sync_helena.sh -n             # dry run, code only
scripts/sync_helena.sh                # code: requirements*.txt, notebooks/*.ipynb, notebooks/*.py, scripts/helena_upgrade.sh
IMAGES=1 scripts/sync_helena.sh -n    # dry run including the photos
IMAGES=1 scripts/sync_helena.sh       # code + photos: 9.66 GB on the first push
```

- Photos go to `data/labeled/<area>/` on helena, JPEGs only
- rsync sends only new or changed files, so later runs are quick
- `--update` on the code means notebooks edited in the remote Jupyter are not clobbered
- The photo push is a mirror (`--delete-after --fuzzy`): a photo renamed or removed locally is renamed or removed in `data/labeled/` on helena, and a renamed one is rebuilt from its old copy there, not uploaded again. Only `*.jpg` under `data/labeled/` can be deleted. Dry run with `-n` to see the `deleting ...` lines first
- After any photo push that renames, adds or removes files, re-run `01_preprocessing` cell 3 (`rebuild=True`) so `data/cache/catalogue.csv` matches
- Nothing comes back from helena: `data/cache/`, `weights/` and results stay there until copied

## 2. On helena: nothing to stage

The notebooks read `data/labeled/<area>/...` directly (`notebooks/leaf_data.py`, `scan`). No copies, no symlinks.

- Class = the member tag in the file name, area = the folder, `indoor` / `outdoor` = the folder's `in_` / `out_` prefix
- Only images with exactly one member tag are catalogued: expect 465 images, 60 members. Skipped: 826 mixed (2+ members), 55 unlabeled. `01_preprocessing` prints these counts
- Not used yet: mixed images (they need a box per member, and `leaf_pipeline.rank_metrics` scores one true member per query)
- Negatives: tag the file `negative` (`..._IMG_1500_negative.jpg`). An image with no tag is skipped, not a negative
- If an earlier version of these notes was followed and `util/stage-data.sh` was run on helena, its links can go:

```bash
cd <project>
find data/full -type l | wc -l       # how many links there are
find data/full -type l -delete -print && find data/full -type d -empty -delete -print
rm -v util/stage-data.sh
```

## 3. On helena: venv, packages and kernel in one go

```bash
<project>/scripts/helena_upgrade.sh -n     # dry run: prints every step
<project>/scripts/helena_upgrade.sh
```

- Makes `venv/` if missing, upgrades pip, installs every package from both requirements files one at a time (a package with no wheel for this Python does not stop the rest), imports each one, asks PyTorch and TensorFlow whether they see the GPU, writes the kernelspec, and ends with a package / install / import table
- Safe to re-run. `SKIP_TF=1` leaves out tensorflow and keras; `PIP_FLAGS=""` is quieter than the default `-v`
- PyTorch goes in last, so if its CUDA libraries clash with TensorFlow's, PyTorch (needed by the first baselines) is the one left working
- PyTorch comes from `https://download.pytorch.org/whl/cu126` by default (the script's `TORCH_INDEX`; confirmed working 2026-12-12), so plain `scripts/helena_upgrade.sh` is enough. `TORCH_INDEX=""` goes back to PyPI. Why: PyPI's default build is for CUDA 13, the driver (550) stops at 12.4, and `torch.cuda.is_available()` is then False
- `ai-edge-torch` is no longer installed by default (`requirements-convert.txt`, `CONVERT=1`): on 2026-12-11 it downgraded torch and typing-extensions, and `import ipykernel` failed with `_TypedDictMeta.__new__() got an unexpected keyword argument 'extra_items'`. The script removes it if present and takes the newest typing-extensions last. Step B of `07` / `08` (LiteRT conversion) needs it: use a separate `venv-convert`
- Still by hand afterwards: restarting Jupyter so it sees the kernel
- `venv/bin/hf auth login` IS needed for `07` (Pl@ntNet), corrected 2026-12-12: its loader fetches the gated DINOv3 base model (`facebook/dinov3-vits16-pretrain-lvd1689m` for `vits`) on every first load. Accept the licence on that model page, make a Read token, log in once on helena. `08` and `05` do not need it
- The manual steps below do the same thing piece by piece, for when something needs doing by hand

## 3a. Later: LiteRT conversion in its own environment

```bash
<project>/scripts/helena_convert.sh setup            # makes venv-convert/ (CPU-only PyTorch by default)
<project>/scripts/helena_convert.sh convert bioclip  # -> weights/bioclip.tflite
<project>/scripts/helena_convert.sh status
```

- `ai-edge-torch` lives only in `venv-convert/`, never in the kernel's `venv/`
- `convert` calls the same `tflite_path()` the notebooks use, so afterwards step B of `07` / `08` finds `weights/<name>.tflite` and runs in the normal kernel without converting
- Also `convert clip`, `convert plantnet [arch]`; `RECOMPUTE=1` rebuilds; `remove` deletes `venv-convert/` and keeps the `.tflite` files
- Not run yet, and `leaf_torch.to_litert` is itself unverified: expect the first conversion to need a fix

## 3b. By hand: venv

```bash
cd <project>
python3 -m venv venv
. venv/bin/activate
pip install --upgrade pip
pip install -v -r requirements.txt
```

If the install fails:

- `01_preprocessing` only needs `ipykernel numpy pandas matplotlib pillow`.
- `05_feature_extractors` adds `ai-edge-litert`, `tensorflow` and `keras`.

### PyTorch notebooks (07_plantnet, 08_clip)

```bash
pip install -v -r requirements-torch.txt
hf auth login        # Pl@ntNet only: its DINOv3 base weights are licence-gated on Hugging Face
```

- Adds `torch`, `torchvision`, `open_clip_torch`, `huggingface_hub`, `ai-edge-torch` to the same venv.
- PyTorch and TensorFlow each pull their own CUDA libraries and the versions can clash. If they do: make a second venv (`venv-torch`) with `requirements-torch.txt` plus `ipykernel numpy pandas matplotlib pillow ai-edge-litert`, and a second kernelspec that points at it.
- `ai-edge-torch` is only needed for step B (conversion to LiteRT). Step A of both notebooks runs without it.
- Downloads land in `weights/` and `third_party/` under the project folder on helena, once.

Check both frameworks see the GPU:

```bash
python -c "import tensorflow as tf; print(tf.__version__, tf.config.list_physical_devices('GPU'))"
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

### Adding OSNet later

Left out on 2026-11-16. Only the OSNet section of `02_load_models` needs it.

```bash
pip install torch torchvision cython
pip install --no-build-isolation "torchreid @ git+https://github.com/KaiyangZhou/deep-person-reid.git"
python -c "import torchreid; print(torchreid.__version__)"
```

- Why not in `requirements.txt`: torchreid's `setup.py` imports numpy and Cython at the top. Pip builds it in an isolated environment without them and fails with `ModuleNotFoundError: No module named 'numpy'`, taking the whole install down with it.
- `--no-build-isolation` builds it against the venv instead.
- It compiles a C extension, so it needs `gcc` and the Python headers (`python3-dev`) on helena. Untested on Python 3.13.
- PyTorch and TensorFlow each pull their own CUDA libraries and the versions can clash. Fallback: a second venv and kernel for PyTorch.

## 4. On helena: kernelspec

```bash
mkdir -p ~/.local/share/jupyter/kernels/osr_leaf
cat > ~/.local/share/jupyter/kernels/osr_leaf/kernel.json <<'EOF'
{
  "argv": [
    "/bin/bash", "-c",
    "cd <project>/notebooks && exec ../venv/bin/python -m ipykernel_launcher -f \"$0\"",
    "{connection_file}"
  ],
  "display_name": "Python (osr_leaf)",
  "language": "python",
  "env": { "PYTHONPATH": "<project>" }
}
EOF
jupyter kernelspec list
```

- The kernel starts in `osr_leaf/notebooks` (not the project folder, unlike the labs): the notebooks find the project root with `Path.cwd().parent`
- Quoted `'EOF'`: keeps the shell from expanding `$0` before it reaches the file
- Absolute paths only: JSON does not expand `~`

## 5. Local: tunnel

```bash
scripts/jupyter_tunnel.sh
```

- Jupyter: http://localhost:8888
- TensorBoard: http://localhost:6006

## 6. PyCharm: pick the kernel

- Choose `Python (osr_leaf)` per notebook
- Sanity check in a cell:

```python
import os, sys
os.getcwd(), sys.executable
# want: <project>/notebooks and .../osr_leaf/venv/bin/python
```

## 7. Run order

Updated 2026-12-13. Paths and callouts: `wip/notes-data-paths-and-boxes.md` (local working notes, not in the repository).

1. Laptop: `scripts/sync_helena.sh` (code, notebooks, box exports)
2. helena: `venv/bin/python util/make_crops.py data/boxes/leaf_boxes_2026-12-13_json_min.json --src data/labeled` (once; the hand-box crops)
3. `01_preprocessing`: catalogue + split, resized copies, augmented copies. `SETS` picks whole photos, or whole photos + crops
4. `09_auto_boxes`: trains the Faster R-CNN boxer, then scores all five extractors with every cropper, side by side
5. `05_feature_extractors`, `07_plantnet` (needs `hf auth login`), `08_clip`: per-model tables and threshold sweeps
6. `04_trained_head`: a small head trained on each extractor's cached embeddings
7. `10_detail_comparisons`: like-for-like crops, whole frame vs hand crop, per member / group, confusions, time spent
8. `11_top5`: top-k for every extractor, score approaches (two prototypes, proto + nn, re-ordering the five, several photos, two extractors). Cached embeddings only
9. `12_prune_quantize`: depth cuts, magnitude pruning with and without fine-tuning, quantization; one row per variant. Trains on the GPU, embeds through LiteRT on the CPU
10. `13_channel_pruning`: EfficientNet-B0 with expanded channels removed, before and after fine-tuning. Run its section 1 check first
11. `util/fetch_inat_negatives.py -n` then without `-n` (downloads iNaturalist photos into `data/negatives/inat/`), then `14_negatives`: strangers as unknown queries, cohort normalization
12. `15_head_with_negatives`: frozen vs head vs head trained with a "none" class of strangers; needs `04` and the iNaturalist photos
13. `16_vit_prune_quantize`: BioCLIP and Pl@ntNet. Sections 1 to 3 in the normal kernel (GPU; shut down the TensorFlow notebooks first), then `scripts/helena_convert.sh variants all` in a terminal, then sections 4 and 5
13. Optional: `scripts/helena_ginjinn.sh all` in a terminal (GinJinn2 in its own conda environment), then `06_ginjinn2` and `09` again
14. Laptop: `scripts/fetch_helena.sh` (`NEGATIVES=1` to bring the iNaturalist photos too; their credits always come) (caches and converted models back)

PyTorch -> LiteRT conversion (BioCLIP, CLIP, Pl@ntNet) has its own environment and kernel, so `ai-edge-torch`'s pins
cannot break the main one again: `scripts/helena_convert.sh setup`, then `convert bioclip` (or pick the kernel
"Python (osr_leaf convert)" and run step B of `07` / `08`). Not yet run.

Retired: the YOLOv4 notebooks `03` and `04` and `leaf_yolo.py` (`notebooks/retired/`). No YOLOv4 `.tflite` was ever converted.

GinJinn2 setup, as found on 2026-12-13: conda only; newest build is CUDA 11.0 with PyTorch 1.7.0; needs `mkl<2024.1` and
the GPU build of torchvision. `scripts/helena_ginjinn.sh setup` does all three.

Where results land (all on helena):

- `data/cache/embeddings/<extractor>__<cropper>__<variant>.npz`: one file per combination; re-runs only compute new images
- `data/cache/boxes/<name>__<variant>.json`
- `data/cache/catalogue.csv` (whole photos) and `catalogue_labeled+crops.csv`
- `weights/`: converted `.tflite` models, the plant detector (`frcnn_plant.pth`), trained heads (`leaf_head__*.keras`)
- Metrics are DataFrames in the notebook only. Nothing writes them to a file yet

## Troubleshooting

- Kernel missing from the picker: check `jupyter kernelspec list`, then restart the Jupyter server
- Tunnel exits immediately: local port 8888 or 6006 already in use
- `ModuleNotFoundError`: the package is missing from the venv; activate it on helena and `pip install` it, then restart the kernel
- `no gallery rows in the catalogue`: `data/labeled/` is empty or missing; push the photos (`IMAGES=1 scripts/sync_helena.sh`)
- `FileNotFoundError` on an image: a photo was renamed after the catalogue was built; re-run `01_preprocessing` cell 3
