"""
v2 pipeline: retrain for the NEW front camera (installed ~Oct/Nov 2026).

Steps (all in one script, features are cached so re-runs are fast):
  1. Build a manifest of old + new-camera images, with an EVENT group per image
     (frames from the same event never end up in both train and test).
  2. Extract MobileNetV3-Small features for several preprocessing variants.
  3. Evaluate with StratifiedGroupKFold on NEW-camera data only
     (optionally adding old-camera data to the training folds only).
  4. Fit the chosen setup on all data and save v2 models + metrics.

Usage:
    python v2_pipeline.py            # full run
"""
import csv
import os
import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import numpy as np
import torch
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from v2_preprocess import VARIANTS, get_backbone, load_and_preprocess

HERE = Path(__file__).resolve().parent
DATA = HERE.parent
# Output version: MODEL_VERSION=v3 writes v3/classifier_v3.joblib etc. (default v2).
# PREV_VERSION=v2 also scores that earlier model on the current data, and separately
# on the frames it never saw (new images since it was trained).
VERSION = os.environ.get("MODEL_VERSION", "v2")
PREV_VERSION = os.environ.get("PREV_VERSION")
OUT = HERE / VERSION
OUT.mkdir(exist_ok=True)
SEED = 42
EXTS = (".jpg", ".jpeg", ".png")

NEW_ROOT = DATA / "Benchmark - new camera"
NEW_NORMAL = NEW_ROOT / "new camera - noramal" / "normal"
NEW_PROBLEMS = NEW_ROOT / "new camera - problems"

NEW_CLASS_MAP = {
    "folds": "Folds",
    "end of material": "End_of_material",
    "tearings": "tearing_process",
    "out of center": "Not_centered",
    "high bubble": "High_bubble",
}

CLASS_ORDER = [
    "normal",
    "End_of_material",
    "Excessive_levitation",
    "Folds",
    "High_bubble",
    "Not_centered",
    "Side_tear",
    "tearing_process",
    "other_problem",
]


# --------------------------------------------------------------------------- #
# 1. Manifest
# --------------------------------------------------------------------------- #
def imgs(d):
    return sorted(p for p in Path(d).iterdir() if p.is_file() and p.suffix.lower() in EXTS)


def num(p):
    m = re.match(r"(\d+)", p.stem)
    return int(m.group(1)) if m else -1


def build_manifest():
    rows = []  # (path, camera, label, cls, group)

    # New camera: normal. Every folder under "new camera - noramal" (normal, normal2, ...).
    # Flat folders -> group runs of consecutive frame numbers; sub-folders -> one group each.
    for ndir in sorted(d for d in NEW_NORMAL.parent.iterdir() if d.is_dir()):
        subs = sorted(d for d in ndir.iterdir() if d.is_dir())
        for ev in subs:
            for p in imgs(ev):
                rows.append((str(p), "new", 0, "normal", f"new_normal_{ndir.name}_{ev.name}"))
        run, prev = 0, None
        for p in sorted(imgs(ndir), key=num):
            n = num(p)
            if prev is not None and n - prev > 20:
                run += 1
            prev = n
            rows.append((str(p), "new", 0, "normal", f"new_normal_{ndir.name}_run{run}"))

    # New camera: problems, <class>/<event>/<frames>
    for cdir in sorted(d for d in NEW_PROBLEMS.iterdir() if d.is_dir()):
        cls = NEW_CLASS_MAP.get(cdir.name.lower())
        if cls is None:
            print(f"WARNING: unknown class folder {cdir.name!r} skipped")
            continue
        for ev in sorted(d for d in cdir.iterdir() if d.is_dir()):
            for p in imgs(ev):
                rows.append((str(p), "new", 1, cls, f"new_{cls}_{ev.name}"))

    # Old cameras (used only as extra training data, never for evaluation)
    for p in imgs(DATA / "Normal"):
        rows.append((str(p), "old", 0, "normal", f"old_{p.stem}"))
    for p in imgs(DATA / "Problems"):
        rows.append((str(p), "old", 1, "other_problem", f"old_{p.stem}"))
    for cdir in sorted(d for d in (DATA / "Classified").iterdir() if d.is_dir()):
        for p in imgs(cdir):
            m = re.search(r"(cam\d_\d{8}_\d{6})", p.name)
            g = m.group(1) if m else p.stem
            rows.append((str(p), "old", 1, cdir.name, f"old_{g}"))

    with open(OUT / f"manifest_{VERSION}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["path", "camera", "label", "cls", "group"])
        w.writerows(rows)
    return rows


# --------------------------------------------------------------------------- #
# 2. Features
# --------------------------------------------------------------------------- #
def extract(rows, variant):
    cache = OUT / f"features_{variant}.npz"
    paths = [r[0] for r in rows]
    have = {}
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        have = dict(zip(z["paths"].tolist(), z["features"]))
    todo = [p for p in paths if p not in have]
    if todo:
        bb = get_backbone()
        t0 = time.time()
        B = 32
        with torch.no_grad():
            for i in range(0, len(todo), B):
                batch = todo[i:i + B]
                x = torch.stack([load_and_preprocess(p, variant) for p in batch])
                f = bb(x).numpy()
                for p, v in zip(batch, f):
                    have[p] = v
                if (i // B) % 10 == 0:
                    print(f"  [{variant}] {i + len(batch)}/{len(todo)}  {time.time() - t0:.0f}s", flush=True)
        np.savez_compressed(cache, paths=np.array(list(have.keys())),
                            features=np.stack(list(have.values())))
    return np.stack([have[p] for p in paths])


# --------------------------------------------------------------------------- #
# 3. Models + evaluation
# --------------------------------------------------------------------------- #
def make_model(kind):
    if kind == "logreg":
        return Pipeline([("scaler", StandardScaler()),
                         ("clf", LogisticRegression(C=0.1, max_iter=2000))])
    return Pipeline([("scaler", StandardScaler(with_mean=False)),
                     ("clf", RandomForestClassifier(n_estimators=300, n_jobs=-1,
                                                    min_samples_leaf=2, random_state=SEED))])


def sample_weights(y, groups):
    """Each event counts equally; each class gets equal total weight."""
    gsize = Counter(groups)
    w = np.array([1.0 / gsize[g] for g in groups])
    for c in np.unique(y):
        m = y == c
        w[m] *= len(y) / (len(np.unique(y)) * w[m].sum())
    return w


def fit(model, X, y, groups):
    model.fit(X, y, clf__sample_weight=sample_weights(y, groups))
    return model


def cv_eval(X, y_bin, y_mc, groups, is_new, kind, use_old, n_splits=5):
    """Out-of-fold predictions for new-camera images."""
    new_idx = np.where(is_new)[0]
    old_idx = np.where(~is_new)[0]
    # stratify folds by fine class so every class appears in several test folds
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    oof_p = np.full(len(new_idx), np.nan)
    oof_mc = np.empty(len(new_idx), dtype=object)
    fold_of = np.full(len(new_idx), -1)
    for k, (tr, te) in enumerate(sgkf.split(X[new_idx], y_mc[new_idx], groups[new_idx])):
        tr_idx = new_idx[tr]
        if use_old:
            tr_idx = np.concatenate([tr_idx, old_idx])
        mb = fit(make_model(kind), X[tr_idx], y_bin[tr_idx], groups[tr_idx])
        oof_p[te] = mb.predict_proba(X[new_idx[te]])[:, 1]
        mm = fit(make_model(kind), X[tr_idx], y_mc[tr_idx], groups[tr_idx])
        oof_mc[te] = mm.predict(X[new_idx[te]])
        fold_of[te] = k
    return oof_p, oof_mc, fold_of


def bin_metrics(y, p, thr=0.5):
    pred = (p >= thr).astype(int)
    cm = confusion_matrix(y, pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return {
        "threshold": thr,
        "roc_auc": float(roc_auc_score(y, p)),
        "accuracy": float((tp + tn) / len(y)),
        "recall_problem": float(tp / (tp + fn)),
        "specificity_normal": float(tn / (tn + fp)),
        "precision_problem": float(tp / (tp + fp)) if tp + fp else 0.0,
        "confusion_matrix": cm.tolist(),
    }


def event_metrics(y, p, groups, thr=0.5):
    """An event counts as detected if >=1 frame is flagged (problem events),
    and a normal run counts as clean only if the share of flagged frames is reported."""
    out = {}
    for g in np.unique(groups):
        m = groups == g
        out[g] = {"label": int(y[m][0]), "frames": int(m.sum()),
                  "flagged_share": float((p[m] >= thr).mean()),
                  "mean_p": float(p[m].mean())}
    return out


def main():
    rows = build_manifest()
    paths = np.array([r[0] for r in rows])
    cam = np.array([r[1] for r in rows])
    y_bin = np.array([r[2] for r in rows])
    y_mc = np.array([r[3] for r in rows])
    groups = np.array([r[4] for r in rows])
    is_new = cam == "new"

    print("Manifest:")
    for (c, k), n in sorted(Counter(zip(cam, y_mc)).items()):
        ng = len(set(groups[(cam == c) & (y_mc == k)]))
        print(f"  {c:4s} {k:22s} frames={n:5d}  events={ng}")

    # Optional: "--setup roi|logreg|new" skips the comparison and trains only that setup.
    # Default after the 2026-11-19 comparison: ROI crop (ignores the right-side wall,
    # which alone separated normal vs problem in the bgonly diagnostic) + logreg, new data only.
    forced = None
    args = sys.argv[1:]
    if args[:1] == ["--setup"]:
        forced = args[1]
        args = args[2:]
        fv, fk, fd = forced.split("|")
    variants = args or (["center", fv] if forced else ["center", "full", "roi", "bgonly"])
    results = {}
    feats = {}
    for v in dict.fromkeys(variants):
        print(f"\nExtracting features: {v}")
        feats[v] = extract(rows, v)

    yb_new = y_bin[is_new]
    ym_new = y_mc[is_new]
    g_new = groups[is_new]
    print("\nCross-validation on NEW-camera images (grouped by event):")
    print(f"{'variant':8s} {'model':7s} {'old?':5s} {'AUC':>6s} {'acc':>6s} {'recall':>7s} {'spec':>6s} {'mc_acc':>7s}")
    for v in dict.fromkeys(variants):
        combos = [("logreg", False), ("rf", False)]
        # old-camera data did not help on 2026-11-19; set V2_WITH_OLD=1 to compare again
        if v != "bgonly" and os.environ.get("V2_WITH_OLD") == "1":
            combos += [("logreg", True), ("rf", True)]
        if forced:
            combos = [(fk, fd == "old+new")] if v == fv else []
        for kind, use_old in combos:
            p, mc, folds = cv_eval(feats[v], y_bin, y_mc, groups, is_new, kind, use_old)
            bm = bin_metrics(yb_new, p)
            mc_acc = float(accuracy_score(ym_new, mc))
            key = f"{v}|{kind}|{'old+new' if use_old else 'new'}"
            results[key] = {"binary": bm, "multiclass_accuracy": mc_acc,
                            "_p": p, "_mc": mc}
            print(f"{v:8s} {kind:7s} {str(use_old):5s} {bm['roc_auc']:6.3f} {bm['accuracy']:6.3f} "
                  f"{bm['recall_problem']:7.3f} {bm['specificity_normal']:6.3f} {mc_acc:7.3f}", flush=True)

    # choose best real (non-bgonly) setup by AUC, tie-break by multiclass acc
    cand = {k: r for k, r in results.items() if not k.startswith("bgonly")}
    best = forced or max(cand, key=lambda k: (round(cand[k]["binary"]["roc_auc"], 3), cand[k]["multiclass_accuracy"]))
    v, kind, data = best.split("|")
    print(f"\nBest setup: {best}")
    br = results[best]

    # threshold for >=95% problem recall on OOF (frame level)
    p = br["_p"]
    thr95 = 0.5
    # keep 0.5 unless recall there is <95%; then lower it until recall >=95%
    for t in np.round(np.arange(0.50, 0.04, -0.01), 2):
        if bin_metrics(yb_new, p, t)["recall_problem"] >= 0.95:
            thr95 = float(t)
            break

    # per-class detection + multiclass confusion
    per_class = {}
    for c in sorted(set(ym_new)):
        m = ym_new == c
        if c == "normal":
            per_class[c] = {"frames": int(m.sum()), "events": len(set(g_new[m])),
                            "specificity@0.5": float((p[m] < 0.5).mean())}
        else:
            per_class[c] = {"frames": int(m.sum()), "events": len(set(g_new[m])),
                            "recall@0.5": float((p[m] >= 0.5).mean()),
                            "events_detected@0.5": int(sum((p[g_new == g] >= 0.5).any() for g in set(g_new[m]))),
                            "type_accuracy": float((br["_mc"][m] == c).mean())}
    labels_present = [c for c in CLASS_ORDER if c in set(ym_new)]
    mc_cm = confusion_matrix(ym_new, br["_mc"].astype(str), labels=labels_present).tolist()

    # 4. Final fit on everything that the best setup uses
    X = feats[v]
    tr = np.ones(len(rows), bool) if data == "old+new" else is_new
    final_bin = fit(make_model(kind), X[tr], y_bin[tr], groups[tr])
    final_mc = fit(make_model(kind), X[tr], y_mc[tr], groups[tr])
    joblib.dump(final_bin, OUT / f"classifier_{VERSION}.joblib")
    joblib.dump(final_mc, OUT / f"classifier_multiclass_{VERSION}.joblib")

    # also evaluate the OLD model on new-camera images for comparison
    old_bin = joblib.load(HERE / "classifier.joblib")
    old_p = old_bin.predict_proba(feats["center"][is_new])[:, 1] if "center" in feats else None

    prev = None
    if PREV_VERSION:
        pdir = HERE / PREV_VERSION
        pmeta = json.loads((pdir / f"metrics_{PREV_VERSION}.json").read_text(encoding="utf-8"))
        pv = pmeta["preprocess"]
        if pv not in feats:
            feats[pv] = extract(rows, pv)
        pbin = joblib.load(pdir / f"classifier_{PREV_VERSION}.joblib")
        pp = pbin.predict_proba(feats[pv][is_new])[:, 1]
        # frames the previous model never saw: features not present in its cache
        pz = np.load(pdir / f"features_{pv}.npz", allow_pickle=True)
        seen = {np.round(f, 4).tobytes() for f in pz["features"]}
        unseen = np.array([np.round(f, 4).tobytes() not in seen for f in feats[pv][is_new]])
        prev = {"version": PREV_VERSION, "all_new_camera": bin_metrics(yb_new, pp),
                "unseen_frames": int(unseen.sum()),
                "unseen_events": int(len(set(g_new[unseen]))),
                "on_unseen": (bin_metrics(yb_new[unseen], pp[unseen])
                              if len(set(yb_new[unseen])) == 2 else
                              {"recall_problem_or_specificity": float(((pp[unseen] >= 0.5) == yb_new[unseen]).mean()),
                               "only_label": int(yb_new[unseen][0]) if unseen.any() else None})}
        # the new model's out-of-fold scores on the same unseen frames, for a fair side-by-side
        prev["new_model_cv_on_unseen"] = (bin_metrics(yb_new[unseen], p[unseen])
                                          if len(set(yb_new[unseen])) == 2 else None)

    metrics = {
        "version": VERSION,
        "trained_at": time.strftime("%Y-%m-%d %H:%M"),
        "preprocess": v,
        "model": kind,
        "training_data": data,
        "class_order": [c for c in CLASS_ORDER if c in set(y_mc[tr])],
        "n_train_frames": int(tr.sum()),
        "evaluation": "5-fold StratifiedGroupKFold on new-camera images, grouped by event (out-of-fold)",
        "cv_binary@0.5": br["binary"],
        "cv_binary@recall95": bin_metrics(yb_new, p, thr95),
        "recommended_threshold": thr95,
        "cv_multiclass_accuracy": br["multiclass_accuracy"],
        "cv_multiclass_confusion": {"labels": labels_present, "matrix": mc_cm},
        "per_class_new_camera": per_class,
        "per_event": event_metrics(yb_new, p, g_new),
        "old_model_on_new_camera": bin_metrics(yb_new, old_p) if old_p is not None else None,
        "previous_model": prev,
        "all_setups": {k: {"binary": r["binary"], "multiclass_accuracy": r["multiclass_accuracy"]}
                       for k, r in results.items()},
    }
    with open(OUT / f"metrics_{VERSION}.json", "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2, ensure_ascii=False)
    print(json.dumps({k: metrics[k] for k in ["cv_binary@0.5", "cv_binary@recall95",
                                              "cv_multiclass_accuracy", "per_class_new_camera",
                                              "old_model_on_new_camera", "previous_model"]}, indent=1))
    print(f"\nSaved -> {OUT}")


if __name__ == "__main__":
    main()
