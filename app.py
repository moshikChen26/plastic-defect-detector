"""
Flask web UI for the plastic-plate defect classifier.

Run:
    python3 app.py
Then open http://localhost:5000
"""
import io
import json
import os
from pathlib import Path

import joblib
import numpy as np
import torch
from flask import Flask, jsonify, render_template, request
from PIL import Image
from torchvision import transforms
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

APP_DIR = Path(__file__).resolve().parent
BINARY_MODEL_PATH = APP_DIR / "classifier.joblib"
MULTI_MODEL_PATH = APP_DIR / "classifier_multiclass.joblib"
METRICS_PATH = APP_DIR / "metrics.json"
METRICS_MC_PATH = APP_DIR / "metrics_multiclass.json"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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

LABEL_DISPLAY = {
    "normal":               {"en": "Normal",                "he": "תקין"},
    "End_of_material":      {"en": "End of material",       "he": "סוף חומר"},
    "Excessive_levitation": {"en": "Excessive levitation",  "he": "ריחוף מוגזם"},
    "Folds":                {"en": "Folds",                 "he": "קיפולים"},
    "Not_centered":         {"en": "Not centered",          "he": "לא ממורכז"},
    "Side_tear":            {"en": "Side tear",             "he": "קרע צד"},
    "tearing_process":      {"en": "Tearing process",       "he": "תהליך קריעה"},
    "other_problem":        {"en": "Other problem",         "he": "בעיה אחרת"},
    "High_bubble":          {"en": "High bubble",           "he": "בועה גבוהה"},
}

# v2 = model retrained for the new front camera (2026-11). Set MODEL_VERSION=v1 to use the old one.
MODEL_VERSION = os.environ.get("MODEL_VERSION", "v2")
V2_DIR = APP_DIR / "v2"
if MODEL_VERSION == "v2":
    BINARY_MODEL_PATH = V2_DIR / "classifier_v2.joblib"
    MULTI_MODEL_PATH = V2_DIR / "classifier_multiclass_v2.joblib"

PREPROCESS = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

print("Loading backbone (MobileNetV3-Small) ...")
_weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1
_m = mobilenet_v3_small(weights=_weights)
BACKBONE = torch.nn.Sequential(
    _m.features, _m.avgpool, torch.nn.Flatten(1)
).eval().to(DEVICE)

print("Loading binary classifier ...")
BIN_MODEL = joblib.load(BINARY_MODEL_PATH)

print("Loading multi-class classifier ...")
MC_MODEL = joblib.load(MULTI_MODEL_PATH)

if MODEL_VERSION == "v2":
    from v2_preprocess import preprocess as _v2_pre
    V2_META = json.loads((V2_DIR / "metrics_v2.json").read_text(encoding="utf-8"))
    PREPROCESS = lambda img: _v2_pre(img, V2_META["preprocess"])  # noqa: E731
    BIN_TEST_ACC = V2_META["cv_binary@0.5"]["accuracy"]
    BIN_TEST_AUC = V2_META["cv_binary@0.5"]["roc_auc"]
    MC_TEST_ACC = V2_META["cv_multiclass_accuracy"]
else:
    with open(METRICS_PATH) as fh:
        BIN_METRICS = json.load(fh)
    with open(METRICS_MC_PATH) as fh:
        MC_METRICS = json.load(fh)
    BIN_TEST_ACC = BIN_METRICS["test_metrics"]["accuracy"]
    BIN_TEST_AUC = BIN_METRICS["test_metrics"]["roc_auc"]
    MC_TEST_ACC = MC_METRICS["test_accuracy"]

# class names in the order of predict_proba columns
if MODEL_VERSION == "v2":
    MC_CLASSES = [str(c) for c in MC_MODEL.classes_]
else:
    MC_CLASSES = [CLASS_ORDER[int(i)] for i in MC_MODEL.classes_]


def featurize(pil_img):
    x = PREPROCESS(pil_img.convert("RGB")).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        f = BACKBONE(x).cpu().numpy()
    return f


def predict(pil_img, threshold=0.5):
    feats = featurize(pil_img)
    p_problem = float(BIN_MODEL.predict_proba(feats)[0, 1])
    is_problem = p_problem >= threshold

    mc_proba = MC_MODEL.predict_proba(feats)[0]
    defect_ranking = []
    for i, cls in enumerate(MC_CLASSES):
        if cls == "normal":
            continue
        defect_ranking.append({"class": cls, "prob": float(mc_proba[i])})
    defect_ranking.sort(key=lambda d: d["prob"], reverse=True)

    if is_problem:
        top = defect_ranking[0]
        defect_type = top["class"]
        defect_conf = top["prob"]
    else:
        defect_type = None
        defect_conf = None

    main_confidence = p_problem if is_problem else (1.0 - p_problem)

    return {
        "verdict": "problem" if is_problem else "normal",
        "verdict_display": LABEL_DISPLAY["normal" if not is_problem else defect_type],
        "p_problem": p_problem,
        "main_confidence": main_confidence,
        "defect_type": defect_type,
        "defect_type_display": LABEL_DISPLAY[defect_type] if defect_type else None,
        "defect_confidence": defect_conf,
        "top3_defects": [
            {**d, "display": LABEL_DISPLAY[d["class"]]}
            for d in defect_ranking[:3]
        ],
        "model_test_accuracy": BIN_TEST_ACC,
        "model_test_roc_auc": BIN_TEST_AUC,
        "defect_classifier_test_accuracy": MC_TEST_ACC,
        "threshold": threshold,
    }


app = Flask(__name__, template_folder=str(APP_DIR / "templates"))


@app.after_request
def _add_cors_headers(resp):
    # Allow POC.html to be opened directly from disk (file://) and still
    # call /predict on http://localhost:5000.
    resp.headers["Access-Control-Allow-Origin"] = "*"
    resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    resp.headers["Access-Control-Allow-Headers"] = "Content-Type"
    return resp


@app.route("/predict", methods=["OPTIONS"])
def predict_options():
    return ("", 204)


@app.route("/")
def index():
    return render_template(
        "index.html",
        bin_acc=BIN_TEST_ACC,
        bin_auc=BIN_TEST_AUC,
        mc_acc=MC_TEST_ACC,
    )


@app.route("/predict", methods=["POST"])
def predict_endpoint():
    f = request.files.get("image")
    if f is None:
        return jsonify({"error": "no image uploaded"}), 400
    threshold = float(request.form.get("threshold", "0.5"))
    try:
        img = Image.open(io.BytesIO(f.read()))
    except Exception as e:
        return jsonify({"error": f"could not read image: {e}"}), 400
    return jsonify(predict(img, threshold=threshold))


@app.route("/healthz")
def healthz():
    return jsonify({"ok": True, "model_version": MODEL_VERSION,
                    "binary_test_accuracy": BIN_TEST_ACC,
                    "multiclass_test_accuracy": MC_TEST_ACC})


if __name__ == "__main__":
    print(f"  model version:               {MODEL_VERSION}")
    print(f"  binary head test acc:        {BIN_TEST_ACC:.3f}")
    print(f"  defect-type head test acc:   {MC_TEST_ACC:.3f}")
    print("Server: http://localhost:5000")
    app.run(host="0.0.0.0", port=5000, debug=False)
