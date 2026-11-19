# Plastic-Plate Machine — Normal vs Problem Classifier

Binary image classifier for the exit window of a plastic-plate manufacturing
machine. Given a new frame, it predicts **normal** or **problem** with a
calibrated probability.

## Architecture (in plain English)

1. **Backbone (frozen)** — `MobileNetV3-Small` pretrained on ImageNet.
   Produces a 576-dim feature vector per image.
2. **Head (trainable)** — `RandomForestClassifier (400 trees, class-balanced)`
   chosen via hold-out validation against Logistic Regression and
   Gradient Boosting (all three landed at the same F1 on val; RF won on AUC).

This split keeps training fast on CPU (no fine-tuning) and gives the
model the visual prior of a network already trained on ~1.3M natural images,
which is what makes 642 training samples enough.

## Dataset

| Class | Source folders | Count |
|---|---|---|
| `normal` (0) | `Normal/` | 251 |
| `problem` (1) | `Problems/` + `Classified/{End_of_material, Excessive_levitation, Folds, Not_centered, Side_tear, tearing_process}` | 391 |
| **Total** | | **642** |

Stratified split, seed = 42:

| Split | Total | Normal | Problem |
|---|---|---|---|
| Train | 448 | 175 | 273 |
| Val | 95 | 37 | 58 |
| Test | 99 | 39 | 60 |

## Test-set results (held-out, never seen during training)

| Metric | Value |
|---|---|
| Accuracy | **93.9%** |
| Precision (problem) | **98.2%** |
| Recall (problem) | **91.7%** |
| F1 (problem) | **94.8%** |
| Recall (normal) / Specificity | **97.4%** |
| ROC-AUC | **0.976** |

Confusion matrix (rows = true, cols = predicted):

|              | pred normal | pred problem |
|---           |---          |---           |
| **normal**   | 38          | 1            |
| **problem**  | 5           | 55           |

See `confusion_matrix.png` and `roc_curve.png`.

### Per-defect-type recall on test set

| Sub-class | Test count | Detected as problem | Recall |
|---|---|---|---|
| End_of_material | 10 | 10 | 100% |
| Excessive_levitation | 1 | 1 | 100% |
| Folds | 29 | 29 | 100% |
| Side_tear | 1 | 1 | 100% |
| tearing_process | 7 | 7 | 100% |
| problems_root (un-sub-classified) | 12 | 7 | **58%** |

> The classified defect types are detected near-perfectly. The five missed
> problems are all from the un-sub-classified `Problems/` folder — these are
> the borderline images that didn't fit any clean defect category. If recall
> is the priority, lower the threshold (see "Tuning" below).

## Files

| File | Purpose |
|---|---|
| `build_manifest.py` | Walk the data folders, build `manifest.csv` (path, label, sub-label, split). |
| `extract_features.py` | Run images once through frozen MobileNetV3-Small, cache features to `features.npz`. |
| `train_classifier.py` | Train + compare LogReg / RF / GB, refit best on train+val, evaluate on test, save `classifier.joblib` and `metrics.json`. |
| `train_multiclass.py` | Train the defect-type head (8 classes), save `classifier_multiclass.joblib` and `metrics_multiclass.json`. |
| `plot_results.py` | Save confusion-matrix and ROC curves. |
| `predict.py` | **CLI** inference on a new image or folder. |
| `app.py` | **Flask web UI** — drag-and-drop image upload, returns verdict + defect type + confidence + model accuracy. |
| `manifest.csv` | Image manifest with splits. |
| `features.npz` | Cached features (kept so you can retrain in <1s without re-running the CNN). |
| `classifier.joblib` | Trained pipeline (scaler + RF). Load with `joblib.load`. |
| `metrics.json` | Full metric dump (val + test + per-sub-class). |
| `confusion_matrix.png`, `roc_curve.png` | Diagnostic plots. |

## Run it

```bash
# 1. Rebuild the dataset manifest (only if files change)
python3 build_manifest.py

# 2. Extract features (one-time; ~17s for 642 images on CPU)
python3 extract_features.py

# 3. Train + evaluate
python3 train_classifier.py
python3 plot_results.py

# 4a. CLI prediction on a new image or folder
python3 predict.py /path/to/new_image.jpg
python3 predict.py /path/to/folder_of_images --threshold 0.5

# 4b. OR run the web UI (drag-and-drop image upload)
python3 app.py
# then open http://localhost:5000
```

Output of `predict.py`:

```
image                                  prediction  P(problem)
new_image_001.jpg                      PROBLEM         0.988
new_image_002.jpg                      normal          0.037
```

## Web UI (`app.py`)

A single-file Flask app that wraps both heads and serves a small drag-and-drop
HTML page. It loads the backbone + classifiers once at startup and exposes:

| Route | Method | Purpose |
|---|---|---|
| `/` | GET | The HTML upload page (English UI with Hebrew labels). |
| `/predict` | POST | `multipart/form-data` with field `image` → JSON verdict. |
| `/healthz` | GET | Liveness + cached test accuracies. |

The result panel shows:

- **Verdict**: `Normal / תקין` or `PROBLEM / זוהתה בעיה`
- **Confidence** in the verdict (binary head probability of the predicted class)
- **Detected defect type** (when problem) — e.g. `Folds / קיפולים`
- **Top-3 candidate defect types** with probabilities
- **Model accuracy on the held-out test set** — binary 93.9%, defect-type 85.9%

Example `curl` to `/predict`:

```bash
curl -F "image=@/path/to/image.jpg" http://localhost:5000/predict
```

```json
{
  "verdict": "problem",
  "p_problem": 0.988,
  "main_confidence": 0.988,
  "defect_type": "Folds",
  "defect_confidence": 0.908,
  "top3_defects": [
    {"class": "Folds", "prob": 0.908},
    {"class": "other_problem", "prob": 0.060},
    {"class": "End_of_material", "prob": 0.015}
  ],
  "model_test_accuracy": 0.939,
  "defect_classifier_test_accuracy": 0.859
}
```

## Tuning the threshold

Default cutoff is `P(problem) ≥ 0.5`. In a manufacturing setting you usually
want **high recall on problems** (catch every defect, even at the cost of more
false alarms). Lower the threshold:

```bash
python3 predict.py /path --threshold 0.3
```

A rough guide from the test-set ROC curve:

| Threshold | Approx recall (problem) | Approx specificity |
|---|---|---|
| 0.50 | 92% | 97% |
| 0.35 | ~95% | ~94% |
| 0.25 | ~97% | ~90% |

(Re-run `plot_results.py` if you want a precise threshold sweep.)

## What I'd do next (if/when you want to push this further)

1. **Active learning on the `problems_root` set** — those 12 unlabeled
   problem images are the only failure mode. A quick triage by an operator
   (label them by defect type, or just verify they're real problems) and a
   retrain pushes recall above 95%.
2. **Fine-tune the backbone** — unfreeze the last 2 MobileNetV3 blocks for
   ~5 epochs. On a GPU this is 1–2 minutes and typically lifts AUC by
   1–2 points.
3. **Multi-class head** — same features, swap binary RF for a softmax head.
   Lets the line operator see *which* defect is happening, not just that
   one is. Folds and End_of_material have enough samples; the rare classes
   (Side_tear=5, Excessive_levitation=5, Not_centered=8) need more data
   first.
4. **Throughput** — current pipeline is ~30 ms / image on CPU. For real-time
   inference convert the backbone to ONNX / OpenVINO, drop another ~3×.
5. **Drift monitoring** — log `P(problem)` distribution per shift; if the
   mean shifts, the camera lens, lighting, or material has changed and the
   model needs a refresh.
