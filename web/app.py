"""
Lightweight web app for the v2 defect model (Vercel deployment).
Same UI and /predict JSON as model_output/app.py, but runs with
numpy + onnxruntime + pillow only (no torch / scikit-learn).

Local run:   python app.py   ->  http://localhost:5000
Model files: model/backbone.onnx + model/heads.json (from export_web_model.py)
"""
import io
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from flask import Flask, jsonify, render_template, request
from PIL import Image

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "model"

LABEL_DISPLAY = {
    "normal":               {"en": "Normal",                "he": "תקין"},
    "End_of_material":      {"en": "End of material",       "he": "סוף חומר"},
    "Excessive_levitation": {"en": "Excessive levitation",  "he": "ריחוף מוגזם"},
    "Folds":                {"en": "Folds",                 "he": "קיפולים"},
    "High_bubble":          {"en": "High bubble",           "he": "בועה גבוהה"},
    "Not_centered":         {"en": "Not centered",          "he": "לא ממורכז"},
    "Side_tear":            {"en": "Side tear",             "he": "קרע צד"},
    "tearing_process":      {"en": "Tearing process",       "he": "תהליך קריעה"},
    "other_problem":        {"en": "Other problem",         "he": "בעיה אחרת"},
}

HEADS = json.loads((MODEL_DIR / "heads.json").read_text(encoding="utf-8"))
PRE = HEADS["preprocess"]
METRICS = HEADS["metrics"]
DEFAULT_THRESHOLD = float(HEADS.get("threshold", 0.5))
SESSION = ort.InferenceSession(str(MODEL_DIR / "backbone.onnx"), providers=["CPUExecutionProvider"])

_MEAN = np.array(PRE["mean"], dtype=np.float32).reshape(3, 1, 1)
_STD = np.array(PRE["std"], dtype=np.float32).reshape(3, 1, 1)


def _head(name):
    h = HEADS[name]
    return (np.array(h["mean"], np.float32), np.array(h["scale"], np.float32),
            np.array(h["coef"], np.float32), np.array(h["intercept"], np.float32), h["classes"])


BIN = _head("binary")
MC = _head("multiclass")


def preprocess(img):
    img = img.convert("RGB")
    w, h = img.size
    l, t, r, b = PRE["roi_box"]
    img = img.crop((int(l * w), int(t * h), int(r * w), int(b * h)))
    img = img.resize((PRE["size"], PRE["size"]), Image.BILINEAR)
    x = np.asarray(img, dtype=np.float32).transpose(2, 0, 1) / 255.0
    return ((x - _MEAN) / _STD)[None].astype(np.float32)


def features(img):
    return SESSION.run(None, {"image": preprocess(img)})[0][0]


def proba(head, f):
    mean, scale, coef, intercept, classes = head
    z = coef @ ((f - mean) / scale) + intercept
    if len(z) == 1:  # binary logistic regression
        p1 = 1.0 / (1.0 + np.exp(-z[0]))
        return dict(zip(classes, [1.0 - p1, p1]))
    e = np.exp(z - z.max())
    return dict(zip(classes, e / e.sum()))


def predict(img, threshold=DEFAULT_THRESHOLD):
    f = features(img)
    p_problem = float(proba(BIN, f)[1])
    is_problem = p_problem >= threshold
    mc = proba(MC, f)
    ranking = sorted(({"class": c, "prob": float(p)} for c, p in mc.items() if c != "normal"),
                     key=lambda d: d["prob"], reverse=True)
    defect = ranking[0] if is_problem else None
    return {
        "verdict": "problem" if is_problem else "normal",
        "verdict_display": LABEL_DISPLAY[defect["class"] if defect else "normal"],
        "p_problem": p_problem,
        "main_confidence": p_problem if is_problem else 1.0 - p_problem,
        "defect_type": defect["class"] if defect else None,
        "defect_type_display": LABEL_DISPLAY[defect["class"]] if defect else None,
        "defect_confidence": defect["prob"] if defect else None,
        "top3_defects": [{**d, "display": LABEL_DISPLAY[d["class"]]} for d in ranking[:3]],
        "model_test_accuracy": METRICS["binary_accuracy"],
        "model_test_roc_auc": METRICS["binary_roc_auc"],
        "defect_classifier_test_accuracy": METRICS["multiclass_accuracy"],
        "threshold": threshold,
        "model_version": HEADS["model_version"],
    }


app = Flask(__name__, template_folder=str(ROOT / "templates"),
            static_folder=str(ROOT / "static"), static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = 4 * 1024 * 1024  # Vercel request body limit is 4.5 MB


@app.after_request
def _cors(resp):
    resp.headers["Access-Control-Allow-Origin"] = "*"
    resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    resp.headers["Access-Control-Allow-Headers"] = "Content-Type"
    return resp


@app.route("/")
def index():
    return render_template("index.html", bin_acc=METRICS["binary_accuracy"],
                           bin_auc=METRICS["binary_roc_auc"], mc_acc=METRICS["multiclass_accuracy"])


@app.route("/predict", methods=["OPTIONS"])
def predict_options():
    return ("", 204)


@app.route("/predict", methods=["POST"])
def predict_endpoint():
    f = request.files.get("image")
    if f is None:
        return jsonify({"error": "no image uploaded"}), 400
    try:
        threshold = float(request.form.get("threshold", DEFAULT_THRESHOLD))
        img = Image.open(io.BytesIO(f.read()))
    except Exception as e:  # noqa: BLE001
        return jsonify({"error": f"could not read image: {e}"}), 400
    return jsonify(predict(img, threshold))


@app.errorhandler(404)
def not_found(_):
    return jsonify({"error": "not found", "path": request.path,
                    "script_root": request.script_root}), 404


@app.errorhandler(413)
def too_large(_):
    return jsonify({"error": "image too large (max 4 MB)"}), 413


@app.route("/healthz")
def healthz():
    return jsonify({"ok": True, "model_version": HEADS["model_version"],
                    "trained_at": HEADS["trained_at"],
                    "binary_test_accuracy": METRICS["binary_accuracy"],
                    "multiclass_test_accuracy": METRICS["multiclass_accuracy"]})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
