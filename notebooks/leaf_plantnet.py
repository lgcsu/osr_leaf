# Pl@ntNet-300K-v2 weights as a plant-specialised extractor.
# Source: https://github.com/plantnet/PlantNet-300K (read 2026-11-16):
#   - six models fine-tuned on 306,087 images of 1,000 plant species: cnxt / cnxs / cnxb (ConvNeXt-Tiny/Small/Base),
#     vits / vitsplus / vitb (ViT-S/16, ViT-S+/16, ViT-B/16)
#   - PyTorch checkpoints, hosted in a Hugging Face collection (and Google Drive)
#   - loaded with the repo's own `model.load_model`; the model returns (embeddings, logits)
#   - initialised from DINOv3, whose weights are licence-gated on Hugging Face (`hf auth login`). The login IS
#     needed even with the fine-tuned checkpoint: load_model -> build_model calls transformers'
#     AutoModel.from_pretrained("facebook/dinov3-...") to make the backbone. Accept the licence on that model page.
#   - embedding sizes: vits / vitsplus 384, cnxt / cnxs / vitb 768, cnxb 1024. Weights tagged "dinov3-license".
import subprocess
import sys

import torch

import leaf_cache as lc
import leaf_litert as ll
import leaf_torch as lt

REPO_URL = "https://github.com/plantnet/PlantNet-300K"
REPO_DIR = lc.THIRD_PARTY_DIR / "PlantNet-300K"

ARCH = "vits"                  # smallest: ViT-S/16. See the list above.
HF_REPO = f"PlantNet/plantnet-300k-v2-{ARCH}"     # one repo per arch (collection page, read 2026-12-12)
HF_FILE = "model.pth"          # the only checkpoint in each repo: 88 MB for vits, 114 MB for cnxt

# From the repo's transforms.py (read 2026-12-12): ValTransform = Resize((224, 224), bicubic) -> CenterCrop(224)
# -> ToTensor -> Normalize(PLANTNET_MEAN, PLANTNET_STD). A straight squash to a square, like LiteRTExtractor.
INPUT_SIZE = 224
MEAN, STD = (0.4425, 0.4695, 0.3266), (0.2353, 0.2219, 0.2325)


def checkpoint_path(arch=ARCH):
    return lc.WEIGHTS_DIR / f"plantnet300kv2_{arch}.pth"


def fetch_repo():
    # Clone once into third_party/ and make its model.py / transforms.py importable
    if not REPO_DIR.exists():
        REPO_DIR.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(REPO_DIR)], check=True)
    if str(REPO_DIR) not in sys.path:
        sys.path.insert(0, str(REPO_DIR))
    return REPO_DIR


def fetch_checkpoint(arch=ARCH, hf_repo=None, hf_file=HF_FILE):
    # Download once into weights/. Skipped entirely if the .pth is already there (e.g. copied by hand).
    path = checkpoint_path(arch)
    if path.exists():
        return path
    hf_repo = hf_repo or f"PlantNet/plantnet-300k-v2-{arch}"     # follows arch, so load("cnxt") gets cnxt's repo
    print(f"    downloading {hf_repo}/{hf_file} -> {path}")
    if not (hf_repo and hf_file):
        raise FileNotFoundError(f"{path} is missing: set HF_REPO / HF_FILE, or download it by hand to that path")
    from huggingface_hub import hf_hub_download
    got = hf_hub_download(repo_id=hf_repo, filename=hf_file, local_dir=str(lc.WEIGHTS_DIR))
    if str(got) != str(path):
        import shutil
        shutil.move(got, path)
    return path


class EmbeddingOnly(torch.nn.Module):
    # The Pl@ntNet model returns (embeddings, logits); extractors and the LiteRT converter want one tensor
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model(x)[0]


def load(arch=ARCH, device="cpu"):
    # -> (embedding-only torch model, the repo's eval transform)
    fetch_repo()
    from model import load_model           # the Pl@ntNet repo's module
    from transforms import ValTransform
    model = load_model(arch, str(fetch_checkpoint(arch)), device=device)
    return EmbeddingOnly(model).eval(), ValTransform()


def torch_extractor(arch=ARCH):
    model, transform = load(arch)
    return lt.TorchExtractor(model, transform)


def tflite_path(arch=ARCH, recompute=False):
    # Converted once; later calls return the cached file without loading PyTorch weights at all
    path = lc.WEIGHTS_DIR / f"plantnet_{arch}.tflite"
    if path.exists() and not recompute:
        return path
    model, _ = load(arch)
    return lt.to_litert(model, f"plantnet_{arch}", INPUT_SIZE, recompute)


def litert_extractor(arch=ARCH):
    return ll.LiteRTExtractor(tflite_path(arch), scale=255.0, mean=MEAN, std=STD)
