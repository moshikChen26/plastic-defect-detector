"""Generate confusion-matrix and ROC plots for the test set."""
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay,
                             confusion_matrix, roc_curve, auc)

OUT_DIR = Path(__file__).resolve().parent
FEAT = OUT_DIR / "features.npz"


def main():
    z = np.load(FEAT, allow_pickle=True)
    X = z["features"]
    y = z["labels"].astype(int)
    splits = z["splits"].astype(str)

    te = splits == "test"
    Xte, yte = X[te], y[te]

    model = joblib.load(OUT_DIR / "classifier.joblib")
    pred = model.predict(Xte)
    proba = model.predict_proba(Xte)[:, 1]

    cm = confusion_matrix(yte, pred)
    fig, ax = plt.subplots(figsize=(5, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                                  display_labels=["Normal", "Problem"])
    disp.plot(ax=ax, cmap="Blues", values_format="d", colorbar=False)
    ax.set_title("Confusion matrix (Test set)")
    fig.tight_layout()
    cm_path = OUT_DIR / "confusion_matrix.png"
    fig.savefig(cm_path, dpi=130)
    plt.close(fig)
    print(f"Saved {cm_path}")

    fpr, tpr, _ = roc_curve(yte, proba)
    roc_auc = auc(fpr, tpr)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(fpr, tpr, lw=2, label=f"ROC (AUC = {roc_auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC curve (Test set)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    roc_path = OUT_DIR / "roc_curve.png"
    fig.savefig(roc_path, dpi=130)
    plt.close(fig)
    print(f"Saved {roc_path}")


if __name__ == "__main__":
    main()
