"""
Export all model versions to a lightweight format for the web deployment (web/).

  web/model/backbone.onnx      MobileNetV3-Small feature extractor (shared by all versions)
  web/model/models.json        registry: versions, preprocessing, metrics, default version
  web/model/v2/heads.json      v2/v3 logistic-regression heads as plain weights (numpy in the app)
  web/model/v3/...
  web/model/v1/binary.onnx     v1 random-forest heads converted with skl2onnx
  web/model/v1/multiclass.onnx

The web app needs only numpy + onnxruntime + pillow (no torch / scikit-learn).
Run after every retrain:   python export_web_model.py
The newest version (first in NEW_CAMERA_VERSIONS) is the default on the web page.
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
IMAGENET = {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}

V1_CLASS_ORDER = ["normal", "End_of_material", "Excessive_levitation", "Folds",
                  "Not_centered", "Side_tear", "tearing_process", "other_problem"]


def logreg_to_dict(pipe):
    scaler, clf = pipe.named_steps["scaler"], pipe.named_steps["clf"]
    mean = scaler.mean_ if scaler.with_mean else np.zeros_like(scaler.scale_)
    return {"classes": [c.item() if hasattr(c, "item") else c for c in clf.classes_],
            "mean": mean.tolist(), "scale": scaler.scale_.tolist(),
            "coef": clf.coef_.tolist(), "intercept": clf.intercept_.tolist()}


def sklearn_to_onnx(pipe, path):
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType
    onx = convert_sklearn(pipe, initial_types=[("features", FloatTensorType([None, 576]))],
                          options={id(pipe.named_steps["clf"]): {"zipmap": False}},
                          target_opset={"": 17, "ai.onnx.ml": 3})
    path.write_bytes(onx.SerializeToString())


# Retrained versions for the new front camera, newest first (the first one is the web default).
NEW_CAMERA_VERSIONS = [
    {"id": "v3", "name": "v3 · new front camera, Dec 2026", "name_he": "v3 · מצלמת חזית חדשה, דצמבר 2026",
     "description": "Retrained on the updated new-camera dataset (Dec 2026), incl. light-material normals. Latest.",
     "description_he": "אומן על ה-dataset המעודכן של המצלמה החדשה (דצמבר 2026), כולל תקינות עם חומר בהיר. העדכני ביותר."},
    {"id": "v2", "name": "v2 · new front camera, Nov 2026", "name_he": "v2 · מצלמת חזית חדשה, נובמבר 2026",
     "description": "First retrain for the new front camera (Nov 2026).",
     "description_he": "האימון הראשון למצלמת החזית החדשה (נובמבר 2026)."},
]


def export_new_camera(info):
    vid = info["id"]
    vdir = HERE / vid
    meta = json.loads((vdir / f"metrics_{vid}.json").read_text(encoding="utf-8"))
    d = OUT / vid
    d.mkdir(parents=True, exist_ok=True)
    pb = joblib.load(vdir / f"classifier_{vid}.joblib")
    pm = joblib.load(vdir / f"classifier_multiclass_{vid}.joblib")
    if meta["model"] == "logreg":
        heads = {"binary": logreg_to_dict(pb), "multiclass": logreg_to_dict(pm)}
        (d / "heads.json").write_text(json.dumps(heads), encoding="utf-8")
        head = {"type": "logreg", "file": f"{vid}/heads.json"}
    else:
        sklearn_to_onnx(pb, d / "binary.onnx")
        sklearn_to_onnx(pm, d / "multiclass.onnx")
        head = {"type": "onnx", "binary": f"{vid}/binary.onnx", "multiclass": f"{vid}/multiclass.onnx",
                "multiclass_classes": [str(c) for c in pm.named_steps["clf"].classes_]}
    if meta["preprocess"] == "roi":
        pre = {"variant": "roi", "roi_box": list(ROI_BOX), "size": 224, **IMAGENET}
    elif meta["preprocess"] == "center":
        pre = {"variant": "center", "resize": 256, "size": 224, **IMAGENET}
    else:
        raise SystemExit(f"{vid}: web app does not implement preprocessing {meta['preprocess']!r}")
    cv = meta["cv_binary@0.5"]
    return {**info, "trained_at": meta["trained_at"], "preprocess": pre, "head": head,
            "threshold": meta["recommended_threshold"],
            "metrics": {"binary_accuracy": cv["accuracy"], "binary_roc_auc": cv["roc_auc"],
                        "multiclass_accuracy": meta["cv_multiclass_accuracy"]},
            "metrics_note": "Measured on new-camera events held out from training (that version's dataset).",
            "metrics_note_he": "נמדד על אירועים ממצלמה חדשה שלא נכללו באימון (ב-dataset של אותה גרסה)."}


def export_v1():
    d = OUT / "v1"
    d.mkdir(parents=True, exist_ok=True)
    sklearn_to_onnx(joblib.load(HERE / "classifier.joblib"), d / "binary.onnx")
    mc = joblib.load(HERE / "classifier_multiclass.joblib")
    sklearn_to_onnx(mc, d / "multiclass.onnx")
    m = json.loads((HERE / "metrics.json").read_text(encoding="utf-8"))["test_metrics"]
    mmc = json.loads((HERE / "metrics_multiclass.json").read_text(encoding="utf-8"))
    newest = next(v["id"] for v in NEW_CAMERA_VERSIONS
                  if (HERE / v["id"] / f"metrics_{v['id']}.json").exists())
    on_new = json.loads((HERE / newest / f"metrics_{newest}.json").read_text(encoding="utf-8"))["old_model_on_new_camera"]
    return {
        "id": "v1",
        "name": "v1 · old cameras",
        "name_he": "v1 · מצלמות ישנות",
        "trained_at": "2026-04-25",
        "description": "Original model, trained on the old cameras (before the camera replacement).",
        "description_he": "המודל המקורי, אומן על המצלמות הישנות (לפני החלפת המצלמה).",
        "preprocess": {"variant": "center", "resize": 256, "size": 224, **IMAGENET},
        "head": {"type": "onnx", "binary": "v1/binary.onnx", "multiclass": "v1/multiclass.onnx",
                 "multiclass_classes": [V1_CLASS_ORDER[int(c)] for c in mc.named_steps["clf"].classes_]},
        "threshold": 0.5,
        "metrics": {"binary_accuracy": m["accuracy"], "binary_roc_auc": m["roc_auc"],
                    "multiclass_accuracy": mmc["test_accuracy"]},
        "metrics_note": (f"Measured on old-camera images. On new-camera images ({newest} dataset): "
                         f"accuracy {on_new['accuracy']:.1%}, ROC-AUC {on_new['roc_auc']:.3f}."),
        "metrics_note_he": (f"נמדד על תמונות ממצלמות ישנות. על תמונות מהמצלמה החדשה (dataset של {newest}): "
                            f"דיוק {on_new['accuracy']:.1%}, ROC-AUC {on_new['roc_auc']:.3f}."),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(get_backbone(), torch.zeros(1, 3, 224, 224), str(OUT / "backbone.onnx"),
                      input_names=["image"], output_names=["features"],
                      dynamic_axes={"image": {0: "batch"}, "features": {0: "batch"}},
                      opset_version=17, dynamo=False)
    versions = [export_new_camera(v) for v in NEW_CAMERA_VERSIONS
                if (HERE / v["id"] / f"classifier_{v['id']}.joblib").exists()] + [export_v1()]
    # older versions: add how they score on the newest version's dataset, so the
    # numbers on the page are not read as "older model is more accurate"
    newest = json.loads((HERE / versions[0]["id"] / f"metrics_{versions[0]['id']}.json").read_text(encoding="utf-8"))
    prev = newest.get("previous_model")
    for v in versions[1:]:
        if prev and prev["version"] == v["id"]:
            a = prev["all_new_camera"]
            v["metrics_note"] += (f" On the {versions[0]['id']} dataset: accuracy {a['accuracy']:.1%}, "
                                  f"normals recognised {a['specificity_normal']:.0%} "
                                  f"({versions[0]['id']}: {newest['cv_binary@0.5']['specificity_normal']:.0%}).")
            v["metrics_note_he"] += (f" על ה-dataset של {versions[0]['id']}: דיוק {a['accuracy']:.1%}, "
                                     f"זיהוי תקינות {a['specificity_normal']:.0%} "
                                     f"(ב-{versions[0]['id']}: {newest['cv_binary@0.5']['specificity_normal']:.0%}).")
    (OUT / "models.json").write_text(json.dumps({"default": versions[0]["id"], "models": versions},
                                                ensure_ascii=False, indent=1), encoding="utf-8")
    old = OUT / "heads.json"   # single-model layout from the first web version
    if old.exists():
        old.unlink()
    print("Saved ->", OUT, [v["id"] for v in versions])


if __name__ == "__main__":
    main()
