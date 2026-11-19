"""
Train a multi-class classifier head over the cached MobileNetV3 features.
Classes:
  - normal
  - End_of_material
  - Excessive_levitation
  - Folds
  - Not_centered
  - Side_tear
  - tearing_process
  - other_problem      <- the un-sub-classified Problems/ folder

Uses the same train/val/test split as the binary model.
Saves classifier_multiclass.joblib + metrics_multiclass.json.
"""
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

OUT_DIR = Path(__file__).resolve().parent
FEAT = OUT_DIR / "features.npz"
SEED = 42

# Map sub_label -> final class name
SUB_TO_CLASS = {
    "normal": "normal",
    "problems_root": "other_problem",
    "End_of_material": "End_of_material",
    "Excessive_levitation": "Excessive_levitation",
    "Folds": "Folds",
    "Not_centered": "Not_centered",
    "Side_tear": "Side_tear",
    "tearing_process": "tearing_process",
}

CLASS_ORDER = [
    "normal",
    "End_of_material",
    "Excessive_levitation",
    "Folds",
    "Not_centered",
    "Side_tear",
    "tearing_process",
    "other_problem",
]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASS_ORDER)}


def main():
    z = np.load(FEAT, allow_pickle=True)
    X = z["features"]
    sub = z["sub_labels"].astype(str)
    splits = z["splits"].astype(str)

    y = np.array([CLASS_TO_IDX[SUB_TO_CLASS[s]] for s in sub], dtype=int)

    tr = splits == "train"
    va = splits == "val"
    te = splits == "test"

    Xtr, ytr = X[tr], y[tr]
    Xva, yva = X[va], y[va]
    Xte, yte = X[te], y[te]

    print(f"Train {Xtr.shape}  Val {Xva.shape}  Test {Xte.shape}")
    print("Class distribution (train):")
    for c in CLASS_ORDER:
        n = int((ytr == CLASS_TO_IDX[c]).sum())
        print(f"  {c:24s} {n}")

    pipe = Pipeline([
        ("scaler", StandardScaler(with_mean=False)),
        ("clf", RandomForestClassifier(
            n_estimators=600,
            max_depth=None,
            class_weight="balanced",
            n_jobs=-1,
            random_state=SEED,
        )),
    ])
    pipe.fit(Xtr, ytr)

    # Validation accuracy (sanity check)
    val_acc = accuracy_score(yva, pipe.predict(Xva))
    print(f"\nVal accuracy (defect-type classifier): {val_acc:.3f}")

    # Refit on train+val for the final test
    Xfull = np.concatenate([Xtr, Xva], axis=0)
    yfull = np.concatenate([ytr, yva], axis=0)
    final = Pipeline([
        ("scaler", StandardScaler(with_mean=False)),
        ("clf", RandomForestClassifier(
            n_estimators=600,
            max_depth=None,
            class_weight="balanced",
            n_jobs=-1,
            random_state=SEED,
        )),
    ])
    final.fit(Xfull, yfull)

    pred = final.predict(Xte)
    test_acc = accuracy_score(yte, pred)
    print(f"\nTest accuracy (defect-type classifier): {test_acc:.3f}\n")

    print(classification_report(
        yte, pred,
        labels=list(range(len(CLASS_ORDER))),
        target_names=CLASS_ORDER,
        digits=3,
        zero_division=0,
    ))

    cm = confusion_matrix(yte, pred, labels=list(range(len(CLASS_ORDER))))

    joblib.dump(final, OUT_DIR / "classifier_multiclass.joblib")
    with open(OUT_DIR / "metrics_multiclass.json", "w") as fh:
        json.dump({
            "class_order": CLASS_ORDER,
            "val_accuracy": float(val_acc),
            "test_accuracy": float(test_acc),
            "confusion_matrix": cm.tolist(),
            "n_train": int(len(ytr)),
            "n_val": int(len(yva)),
            "n_test": int(len(yte)),
        }, fh, indent=2)
    print("\nSaved -> classifier_multiclass.joblib")
    print("Saved -> metrics_multiclass.json")


if __name__ == "__main__":
    main()
