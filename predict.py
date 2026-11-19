"""
Inference: classify a new image (or folder of images) as 'normal' or 'problem'.

Usage:
    python3 predict.py <image_or_dir> [--threshold 0.5]

Loads the trained pipeline (classifier.joblib) and the same MobileNetV3-Small
backbone that was used to extract training features.
"""
import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

OUT_DIR = Path(__file__).resolve().parent
MODEL_PATH = OUT_DIR / "classifier.joblib"          # v1 (old cameras)
V2_DIR = OUT_DIR / "v2"                              # v2 (new front camera, 2026-11)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

PREPROCESS = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

_BACKBONE = None


def get_backbone():
    global _BACKBONE
    if _BACKBONE is None:
        weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1
        m = mobilenet_v3_small(weights=weights)
        _BACKBONE = torch.nn.Sequential(
            m.features, m.avgpool, torch.nn.Flatten(1)
        ).eval().to(DEVICE)
    return _BACKBONE


def featurize_v2(image_paths, variant):
    from v2_preprocess import get_backbone as bb2, load_and_preprocess
    bb = bb2()
    with torch.no_grad():
        return np.concatenate([bb(load_and_preprocess(p, variant).unsqueeze(0)).numpy()
                               for p in image_paths], axis=0)


def featurize(image_paths):
    bb = get_backbone()
    feats = []
    with torch.no_grad():
        for p in image_paths:
            img = Image.open(p).convert("RGB")
            x = PREPROCESS(img).unsqueeze(0).to(DEVICE)
            feats.append(bb(x).cpu().numpy())
    return np.concatenate(feats, axis=0)


def collect_paths(target):
    p = Path(target)
    if p.is_file():
        return [p]
    if p.is_dir():
        exts = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
        return [f for f in sorted(p.iterdir())
                if f.is_file() and f.suffix.lower() in exts]
    raise FileNotFoundError(target)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path", help="Image file or folder of images")
    ap.add_argument("--threshold", type=float, default=0.5,
                    help="Probability cutoff for the 'problem' class (default 0.5)")
    ap.add_argument("--model", choices=["v1", "v2"], default="v2",
                    help="v2 = new front camera (default), v1 = old cameras")
    args = ap.parse_args()

    paths = collect_paths(args.path)
    if not paths:
        print("No images found.", file=sys.stderr)
        sys.exit(1)

    if args.model == "v2":
        import json
        meta = json.loads((V2_DIR / "metrics_v2.json").read_text(encoding="utf-8"))
        model = joblib.load(V2_DIR / "classifier_v2.joblib")
        mc = joblib.load(V2_DIR / "classifier_multiclass_v2.joblib")
        feats = featurize_v2(paths, meta["preprocess"])
        types = mc.predict(feats)
    else:
        model = joblib.load(MODEL_PATH)
        feats = featurize(paths)
        types = [""] * len(paths)
    proba = model.predict_proba(feats)[:, 1]
    pred = (proba >= args.threshold).astype(int)

    print(f"{'image':60s}  {'prediction':10s}  {'P(problem)':>10s}  defect_type")
    print("-" * 105)
    for path, pr, pb, t in zip(paths, pred, proba, types):
        label = "PROBLEM" if pr == 1 else "normal"
        print(f"{str(path)[-60:]:60s}  {label:10s}  {pb:>10.3f}  {t if pr == 1 else ''}")


if __name__ == "__main__":
    main()
