# BioCLIP's vision encoder as the biology-wide extractor, through the open_clip package (pip: open_clip_torch).
# Only the image tower is used: image -> embedding. The text tower is not needed for re-identification.
# Plain CLIP is kept as a generic reference: pass *GENERIC to any function below.
import leaf_cache as lc
import leaf_litert as ll
import leaf_torch as lt

# BioCLIP (report variant): CLIP ViT-B/16 trained on TreeOfLife-10M; 512-d image embedding, 224x224 input.
# UNVERIFIED: the hub id is from the model card (https://huggingface.co/imageomics/bioclip), not yet run here.
MODEL = "hf-hub:imageomics/bioclip"
PRETRAINED = None              # the hub id already names the weights
GENERIC = ("ViT-B-32", "openai")   # the usual small CLIP, trained on image-caption pairs, not on plants
INPUT_SIZE = 224

# CLIP's own normalisation (not the ImageNet values). BioCLIP started from OpenAI CLIP, so it should share
# these: check against the transform load() returns before trusting the LiteRT path.
MEAN = (0.48145466, 0.4578275, 0.40821073)
STD = (0.26862954, 0.26130258, 0.27577711)

CACHE_DIR = lc.WEIGHTS_DIR / "open_clip"       # open_clip downloads here once


def load(model=MODEL, pretrained=PRETRAINED):
    # -> (image tower as a torch module, CLIP's eval transform). Weights are downloaded once into weights/open_clip.
    import open_clip
    clip, _, preprocess = open_clip.create_model_and_transforms(model, pretrained=pretrained,
                                                                cache_dir=str(CACHE_DIR))
    return clip.visual.eval(), preprocess


def name(model=MODEL, pretrained=PRETRAINED):
    # File / cache name: "bioclip" for the hub model, "clip_vit-b-32_openai" for a stock open_clip one
    if model.startswith("hf-hub:"):
        return model.split("/")[-1].lower()
    return f"clip_{model}_{pretrained}".lower().replace("/", "-")


def torch_extractor(model=MODEL, pretrained=PRETRAINED, squash=False):
    # CLIP's own transform resizes the short side to 224 and keeps the middle square: a 4:3 photo loses the
    # outer 12.5% on each long side. squash=True resizes the whole photo to 224x224 instead (nothing cut,
    # proportions changed), which is what LiteRTExtractor does on the Pi.
    visual, preprocess = load(model, pretrained)
    if squash:
        from torchvision import transforms as T
        normalize = next(step for step in preprocess.transforms if isinstance(step, T.Normalize))
        print(f"    replacing CLIP's transform {[type(step).__name__ for step in preprocess.transforms]} with a squash")
        preprocess = T.Compose([T.Resize((INPUT_SIZE, INPUT_SIZE), interpolation=T.InterpolationMode.BICUBIC),
                                T.ToTensor(), normalize])
    return lt.TorchExtractor(visual, preprocess)


def tflite_path(model=MODEL, pretrained=PRETRAINED, recompute=False):
    # Converted once; later calls return the cached file without touching PyTorch
    path = lc.WEIGHTS_DIR / f"{name(model, pretrained)}.tflite"
    if path.exists() and not recompute:
        return path
    visual, _ = load(model, pretrained)
    return lt.to_litert(visual, name(model, pretrained), INPUT_SIZE, recompute)


def litert_extractor(model=MODEL, pretrained=PRETRAINED):
    # Note: CLIP's own transform resizes the short side then centre-crops; LiteRTExtractor squashes to a square.
    return ll.LiteRTExtractor(tflite_path(model, pretrained), scale=255.0, mean=MEAN, std=STD)
