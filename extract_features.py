"""
Extract deep features from images using a pretrained MobileNetV3-Small backbone.
We freeze the backbone and pool the global average features (576-dim).
Features are cached to .npz so the classifier head can be re-trained quickly.

CPU-friendly: each image is forwarded once.
"""
import csv
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

OUT_DIR = Path(__file__).resolve().parent
MANIFEST = OUT_DIR / "manifest.csv"
FEATURE_FILE = OUT_DIR / "features.npz"
IMG_SIZE = 224
BATCH = 32
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class ManifestDataset(Dataset):
    def __init__(self, rows, tfm):
        self.rows = rows
        self.tfm = tfm

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        path, label, sub, split = self.rows[i]
        img = Image.open(path).convert("RGB")
        return self.tfm(img), int(label), sub, split, path


def load_manifest():
    rows = []
    with open(MANIFEST, encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for r in reader:
            rows.append((r["path"], int(r["label"]), r["sub_label"], r["split"]))
    return rows


def build_backbone():
    weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1
    model = mobilenet_v3_small(weights=weights)
    # Take features + global pool, drop classifier head
    backbone = torch.nn.Sequential(model.features, model.avgpool, torch.nn.Flatten(1))
    backbone.eval().to(DEVICE)
    return backbone, weights.transforms()


def main():
    rows = load_manifest()
    backbone, base_tfm = build_backbone()

    # Use the canonical preprocessing the weights expect
    tfm = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    ds = ManifestDataset(rows, tfm)
    dl = DataLoader(ds, batch_size=BATCH, shuffle=False,
                    num_workers=0, pin_memory=False)

    feats, labels, subs, splits, paths = [], [], [], [], []
    t0 = time.time()
    with torch.no_grad():
        for i, (x, y, sub, split, path) in enumerate(dl):
            x = x.to(DEVICE)
            f = backbone(x).cpu().numpy()
            feats.append(f)
            labels.extend(y.tolist())
            subs.extend(sub)
            splits.extend(split)
            paths.extend(path)
            if i % 5 == 0:
                done = (i + 1) * BATCH
                print(f"  batch {i + 1}/{len(dl)}  ({min(done, len(ds))}/{len(ds)})  "
                      f"elapsed={time.time() - t0:.1f}s")

    feats = np.concatenate(feats, axis=0)
    print(f"Features shape: {feats.shape}")
    np.savez_compressed(
        FEATURE_FILE,
        features=feats,
        labels=np.array(labels, dtype=np.int64),
        sub_labels=np.array(subs),
        splits=np.array(splits),
        paths=np.array(paths),
    )
    print(f"Saved -> {FEATURE_FILE}  ({FEATURE_FILE.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
