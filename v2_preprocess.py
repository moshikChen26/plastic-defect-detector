"""
Shared preprocessing + backbone for the v2 models.
Training (v2_pipeline.py) and inference (predict.py / app.py) must use the
same variant, which is stored in v2/metrics_v2.json under "preprocess".
"""
import torch
from PIL import Image
from torchvision import transforms
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

_NORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# Boxes are fractions of width/height so other resolutions still work.
# ROI = the exit window of the NEW front camera, without the timestamp band
# (top ~5%) and without the wall/curtain on the right (x > ~83%).
ROI_BOX = (0.0, 0.055, 0.83, 1.0)
BG_BOX = (0.83, 0.055, 1.0, 1.0)   # diagnostic only: right-side background

VARIANTS = ["center", "full", "roi", "bgonly"]


def _crop(img, box):
    w, h = img.size
    l, t, r, b = box
    return img.crop((int(l * w), int(t * h), int(r * w), int(b * h)))


def preprocess(img, variant):
    img = img.convert("RGB")
    if variant == "center":          # original v1 behaviour
        img = transforms.CenterCrop(224)(transforms.Resize(256)(img))
    elif variant == "full":          # whole frame, squashed
        img = img.resize((224, 224), Image.BILINEAR)
    elif variant == "roi":
        img = _crop(img, ROI_BOX).resize((224, 224), Image.BILINEAR)
    elif variant == "bgonly":
        img = _crop(img, BG_BOX).resize((224, 224), Image.BILINEAR)
    else:
        raise ValueError(variant)
    return _NORM(img)


def load_and_preprocess(path, variant):
    with Image.open(path) as im:
        return preprocess(im, variant)


_BB = None


def get_backbone():
    global _BB
    if _BB is None:
        m = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1)
        _BB = torch.nn.Sequential(m.features, m.avgpool, torch.nn.Flatten(1)).eval()
    return _BB
