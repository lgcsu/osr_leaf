# PyTorch side, shared by the Pl@ntNet and CLIP modules: run a model directly (for accuracy numbers on
# helena) and convert it to LiteRT once (for the Pi). Needs the packages in requirements-torch.txt.
import numpy as np
import torch

import leaf_cache as lc


class TorchExtractor:
    """crop (PIL image) -> unit-length embedding, running the PyTorch model directly.

    model(x) must return the embedding tensor; transform is the model's own eval transform (PIL -> tensor).
    Not for the Pi: use this to get accuracy numbers before, or without, a LiteRT conversion.
    """

    def __init__(self, model, transform, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.eval().to(self.device)
        self.transform = transform

    def __call__(self, crop):
        x = self.transform(crop.convert("RGB")).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            vector = self.model(x).reshape(-1).float().cpu().numpy()
        return vector / (np.linalg.norm(vector) + 1e-9)


def to_litert(model, name, input_size=224, recompute=False):
    # PyTorch module -> weights/<name>.tflite, cached. The module must map a (1, 3, H, W) float tensor
    # to the embedding. Converter: litert-torch (ai-edge-torch was renamed; the old name is now an empty shim).
    # Converted BioCLIP and Pl@ntNet ViT-S on 2026-12-14 (litert-torch 0.11.1, CPU).
    def build(tmp):
        import litert_torch             # imported here so the accuracy notebooks never need it
        sample = (torch.randn(1, 3, input_size, input_size),)
        edge = litert_torch.convert(model.eval().cpu(), sample)
        edge.export(str(tmp))

    return lc.cached_file(lc.WEIGHTS_DIR / f"{name}.tflite", build, recompute)


def count_params(model):
    n = sum(p.numel() for p in model.parameters())
    return {"params": n, "float32_mb": n * 4 / 1e6}
