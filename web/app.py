"""
Lightweight web app for the defect models (Vercel deployment).
Same UI and /predict JSON as model_output/app.py, but runs with
numpy + onnxruntime + pillow only (no torch / scikit-learn).
Several model versions are served; the page lets the user pick one
(form field "model"), and the newest one is the default.

Local run:   python app.py   ->  http://localhost:5000
Model files: model/models.json + model/<version>/... (from export_web_model.py)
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

REGISTRY = json.loads((MODEL_DIR / "models.json").read_text(encoding="utf-8"))
DEFAULT_MODEL = REGISTRY["default"]
BACKBONE = ort.InferenceSession(str(MODEL_DIR / "backbone.onnx"), providers=["CPUExecutionProvider"])


def _logreg(h):
    return (np.array(h["mean"], np.float32), np.array(h["scale"], np.float32),
            np.array(h["coef"], np.float32), np.array(h["intercept"], np.float32), h["classes"])


def _logreg_proba(head, f):
    mean, scale, coef, intercept, classes = head
    z = coef @ ((f - mean) / scale) + intercept
    if len(z) == 1:  # binary logistic regression
        p1 = 1.0 / (1.0 + np.exp(-z[0]))
        return dict(zip(classes, [1.0 - p1, p1]))
    e = np.exp(z - z.max())
    return dict(zip(classes, e / e.sum()))


class Model:
    def __init__(self, spec):
        self.spec = spec
        self.id = spec["id"]
        self.pre = spec["preprocess"]
        self.mean = np.array(self.pre["mean"], np.float32).reshape(3, 1, 1)
        self.std = np.array(self.pre["std"], np.float32).reshape(3, 1, 1)
        head = spec["head"]
        if head["type"] == "logreg":
            h = json.loads((MODEL_DIR / head["file"]).read_text(encoding="utf-8"))
            self.bin, self.mc = _logreg(h["binary"]), _logreg(h["multiclass"])
        else:  # sklearn pipelines converted to ONNX
            opts = dict(providers=["CPUExecutionProvider"])
            self.bin = ort.InferenceSession(str(MODEL_DIR / head["binary"]), **opts)
            self.mc = ort.InferenceSession(str(MODEL_DIR / head["multiclass"]), **opts)
            self.mc_classes = head["multiclass_classes"]

    def preprocess(self, img):
        img = img.convert("RGB")
        pre, size = self.pre, self.pre["size"]
        if pre["variant"] == "roi":
            w, h = img.size
            l, t, r, b = pre["roi_box"]
            img = img.crop((int(l * w), int(t * h), int(r * w), int(b * h)))
            img = img.resize((size, size), Image.BILINEAR)
        elif pre["variant"] == "center":  # torchvision Resize(256) + CenterCrop(224)
            w, h = img.size
            short, long_ = (w, h) if w <= h else (h, w)
            new_short, new_long = pre["resize"], int(pre["resize"] * long_ / short)
            nw, nh = (new_short, new_long) if w <= h else (new_long, new_short)
            img = img.resize((nw, nh), Image.BILINEAR)
            top, left = int(round((nh - size) / 2.0)), int(round((nw - size) / 2.0))
            img = img.crop((left, top, left + size, top + size))
        else:
            raise ValueError(pre["variant"])
        x = np.asarray(img, dtype=np.float32).transpose(2, 0, 1) / 255.0
        return ((x - self.mean) / self.std)[None].astype(np.float32)

    def features(self, img):
        return BACKBONE.run(None, {"image": self.preprocess(img)})[0][0]

    def probas(self, f):
        if self.spec["head"]["type"] == "logreg":
            return float(_logreg_proba(self.bin, f)[1]), _logreg_proba(self.mc, f)
        x = f[None].astype(np.float32)
        pb = self.bin.run(["probabilities"], {"features": x})[0][0]
        pm = self.mc.run(["probabilities"], {"features": x})[0][0]
        return float(pb[1]), dict(zip(self.mc_classes, pm.tolist()))


MODELS = {m["id"]: Model(m) for m in REGISTRY["models"]}


def model_info(m):
    s = m.spec
    info = {k: s[k] for k in ["id", "name", "name_he", "trained_at", "description", "description_he",
                              "metrics", "metrics_note", "metrics_note_he", "threshold"]}
    info["default"] = m.id == DEFAULT_MODEL
    return info


def predict(img, model_id=None, threshold=None):
    m = MODELS[model_id or DEFAULT_MODEL]
    if threshold is None:
        threshold = float(m.spec["threshold"])
    p_problem, mc = m.probas(m.features(img))
    is_problem = p_problem >= threshold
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
        "model_test_accuracy": m.spec["metrics"]["binary_accuracy"],
        "model_test_roc_auc": m.spec["metrics"]["binary_roc_auc"],
        "defect_classifier_test_accuracy": m.spec["metrics"]["multiclass_accuracy"],
        "threshold": threshold,
        "model_version": m.id,
        "model": model_info(m),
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
    models = [model_info(m) for m in MODELS.values()]
    return render_template("index.html", models=models, default_model=DEFAULT_MODEL,
                           current=model_info(MODELS[DEFAULT_MODEL]))


@app.route("/models")
def models_endpoint():
    return jsonify({"default": DEFAULT_MODEL, "models": [model_info(m) for m in MODELS.values()]})


@app.route("/predict", methods=["OPTIONS"])
def predict_options():
    return ("", 204)


@app.route("/predict", methods=["POST"])
def predict_endpoint():
    f = request.files.get("image")
    if f is None:
        return jsonify({"error": "no image uploaded"}), 400
    model_id = request.form.get("model") or DEFAULT_MODEL
    if model_id not in MODELS:
        return jsonify({"error": f"unknown model {model_id!r}", "available": list(MODELS)}), 400
    try:
        thr = request.form.get("threshold")
        threshold = float(thr) if thr else None
        img = Image.open(io.BytesIO(f.read()))
    except Exception as e:  # noqa: BLE001
        return jsonify({"error": f"could not read image: {e}"}), 400
    return jsonify(predict(img, model_id, threshold))


@app.errorhandler(404)
def not_found(_):
    return jsonify({"error": "not found", "path": request.path,
                    "script_root": request.script_root}), 404


@app.errorhandler(413)
def too_large(_):
    return jsonify({"error": "image too large (max 4 MB)"}), 413


@app.route("/healthz")
def healthz():
    d = MODELS[DEFAULT_MODEL].spec
    return jsonify({"ok": True, "default_model": DEFAULT_MODEL, "models": list(MODELS),
                    "trained_at": d["trained_at"],
                    "binary_test_accuracy": d["metrics"]["binary_accuracy"],
                    "multiclass_test_accuracy": d["metrics"]["multiclass_accuracy"]})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
