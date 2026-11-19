"""
Build a CSV manifest of all images with binary labels (0 = normal, 1 = problem).
Stratified split: 70% train / 15% val / 15% test.
"""
import os
import csv
import random
from pathlib import Path

DATA_ROOT = Path(__file__).resolve().parent.parent  # Training Dataset
OUT_DIR = Path(__file__).resolve().parent
SEED = 42

random.seed(SEED)


def collect():
    rows = []
    # Normal class -> 0
    for f in sorted(os.listdir(DATA_ROOT / "Normal")):
        if f.lower().endswith((".jpg", ".jpeg", ".png")):
            rows.append((str(DATA_ROOT / "Normal" / f), 0, "normal"))

    # Problems folder -> 1 (sub_label=problems_root)
    if (DATA_ROOT / "Problems").exists():
        for f in sorted(os.listdir(DATA_ROOT / "Problems")):
            if f.lower().endswith((".jpg", ".jpeg", ".png")):
                rows.append((str(DATA_ROOT / "Problems" / f), 1, "problems_root"))

    # Classified subfolders -> 1 (sub_label=class)
    cls_root = DATA_ROOT / "Classified"
    if cls_root.exists():
        for sub in sorted(os.listdir(cls_root)):
            sub_dir = cls_root / sub
            if sub_dir.is_dir():
                for f in sorted(os.listdir(sub_dir)):
                    if f.lower().endswith((".jpg", ".jpeg", ".png")):
                        rows.append((str(sub_dir / f), 1, sub))
    return rows


def stratified_split(rows, train_ratio=0.70, val_ratio=0.15):
    by_label = {0: [], 1: []}
    for r in rows:
        by_label[r[1]].append(r)
    splits = {"train": [], "val": [], "test": []}
    for label, items in by_label.items():
        random.shuffle(items)
        n = len(items)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)
        splits["train"].extend(items[:n_train])
        splits["val"].extend(items[n_train:n_train + n_val])
        splits["test"].extend(items[n_train + n_val:])
    for k in splits:
        random.shuffle(splits[k])
    return splits


def main():
    rows = collect()
    print(f"Total images: {len(rows)}  (normal={sum(1 for r in rows if r[1] == 0)}, "
          f"problem={sum(1 for r in rows if r[1] == 1)})")
    splits = stratified_split(rows)
    out = OUT_DIR / "manifest.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["path", "label", "sub_label", "split"])
        for split, items in splits.items():
            for path, label, sub in items:
                w.writerow([path, label, sub, split])
    for split, items in splits.items():
        n0 = sum(1 for r in items if r[1] == 0)
        n1 = sum(1 for r in items if r[1] == 1)
        print(f"  {split}: total={len(items)}  normal={n0}  problem={n1}")
    print(f"Saved manifest -> {out}")


if __name__ == "__main__":
    main()
