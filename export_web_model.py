"""
Export the v2 model to a lightweight format for the web deployment (web/):
  - web/model/backbone.onnx : MobileNetV3-Small feature extractor (576-dim)
  - web/model/heads.json    : scaler + logistic-regression weights for both heads,
                              preprocessing settings and CV metrics
The web app then needs only numpy + onnxruntime + pillow (no torch / sklearn).

Run after every retrain:   python export_web_model.py
"""
import json
from pathlib import Path

import joblib
import numpy as np
import torch

from v2_preprocess import ROI_BOX, get_backbone

HERE = Path(__file__).resolve().parent
V2 = HERE / "v2"
OUT = HERE / "web" / "model"
OUT.mkdir(parents=True, exist_ok=True)


def head_to_dict(pipe):
    scaler = pipe.named_steps["scaler"]
    clf = pipe.named_steps["clf"]
    if clf.__class__.__name__ != "LogisticRegression":
        raise SystemExit("Web export supports only the logistic-regression head (v2 'logreg').")
    mean = scaler.mean_ if scaler.with_mean else np.zeros_like(scaler.scale_)
    return {
        "classes": [c.item() if hasattr(c, "item") else c for c in clf.classes_],
        "mean": mean.tolist(),
        "scale": scaler.scale_.tolist(),
        "coef": clf.coef_.tolist(),
        "intercept": clf.intercept_.tolist(),
    }


def main():
    meta = json.loads((V2 / "metrics_v2.json").read_text(encoding="utf-8"))
    if meta["preprocess"] != "roi":
        raise SystemExit(f"Web app implements the 'roi' preprocessing, model uses {meta['preprocess']!r}")

    bb = get_backbone()
    torch.onnx.export(bb, torch.zeros(1, 3, 224, 224), str(OUT / "backbone.onnx"),
                      input_names=["image"], output_names=["features"],
                      dynamic_axes={"image": {0: "batch"}, "features": {0: "batch"}},
                      opset_version=17, dynamo=False)

    heads = {
        "model_version": "v2",
        "trained_at": meta["trained_at"],
        "preprocess": {"variant": "roi", "roi_box": list(ROI_BOX), "size": 224,
                       "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
        "binary": head_to_dict(joblib.load(V2 / "classifier_v2.joblib")),
        "multiclass": head_to_dict(joblib.load(V2 / "classifier_multiclass_v2.joblib")),
        "metrics": {
            "binary_accuracy": meta["cv_binary@0.5"]["accuracy"],
            "binary_roc_auc": meta["cv_binary@0.5"]["roc_auc"],
            "recall_problem": meta["cv_binary@0.5"]["recall_problem"],
            "specificity_normal": meta["cv_binary@0.5"]["specificity_normal"],
            "multiclass_accuracy": meta["cv_multiclass_accuracy"],
        },
        "threshold": meta["recommended_threshold"],
    }
    (OUT / "heads.json").write_text(json.dumps(heads), encoding="utf-8")
    print("Saved ->", OUT)


if __name__ == "__main__":
    main()
