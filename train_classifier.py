"""
Train a binary classifier head on top of cached MobileNetV3 features.
- Compares Logistic Regression vs Random Forest vs Gradient Boosting via val set.
- Picks best, fits on train+val, evaluates on test.
- Saves the chosen sklearn pipeline + feature scaler to disk (joblib).
"""
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

OUT_DIR = Path(__file__).resolve().parent
FEAT = OUT_DIR / "features.npz"
SEED = 42


def load():
    z = np.load(FEAT, allow_pickle=True)
    return (z["features"], z["labels"].astype(int),
            z["splits"].astype(str), z["paths"].astype(str),
            z["sub_labels"].astype(str))


def evaluate(model, X, y, name):
    p = model.predict(X)
    proba = model.predict_proba(X)[:, 1]
    return {
        "split": name,
        "accuracy": float(accuracy_score(y, p)),
        "precision_problem": float(precision_score(y, p, pos_label=1, zero_division=0)),
        "recall_problem": float(recall_score(y, p, pos_label=1, zero_division=0)),
        "f1_problem": float(f1_score(y, p, pos_label=1, zero_division=0)),
        "precision_normal": float(precision_score(y, p, pos_label=0, zero_division=0)),
        "recall_normal": float(recall_score(y, p, pos_label=0, zero_division=0)),
        "f1_normal": float(f1_score(y, p, pos_label=0, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, proba)),
        "confusion_matrix": confusion_matrix(y, p).tolist(),
        "support": int(len(y)),
    }


def main():
    X, y, splits, paths, subs = load()
    tr = splits == "train"
    va = splits == "val"
    te = splits == "test"
    Xtr, ytr = X[tr], y[tr]
    Xva, yva = X[va], y[va]
    Xte, yte = X[te], y[te]

    print(f"Train: {Xtr.shape}  Val: {Xva.shape}  Test: {Xte.shape}")

    candidates = {
        "logreg": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                max_iter=2000, class_weight="balanced",
                C=1.0, solver="liblinear", random_state=SEED)),
        ]),
        "rf": Pipeline([
            ("scaler", StandardScaler(with_mean=False)),
            ("clf", RandomForestClassifier(
                n_estimators=400, max_depth=None,
                class_weight="balanced", n_jobs=-1, random_state=SEED)),
        ]),
        "gb": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", GradientBoostingClassifier(
                n_estimators=300, max_depth=3,
                learning_rate=0.05, random_state=SEED)),
        ]),
    }

    val_scores = {}
    fitted = {}
    for name, mdl in candidates.items():
        mdl.fit(Xtr, ytr)
        fitted[name] = mdl
        m = evaluate(mdl, Xva, yva, "val")
        val_scores[name] = m
        print(f"[{name}] val  acc={m['accuracy']:.3f}  "
              f"f1_problem={m['f1_problem']:.3f}  "
              f"recall_problem={m['recall_problem']:.3f}  "
              f"roc_auc={m['roc_auc']:.3f}")

    # Choose by F1 on the problem class (defect detection is recall-sensitive,
    # but we want a balanced view). Tie-break: ROC-AUC.
    best_name = max(
        val_scores,
        key=lambda n: (val_scores[n]["f1_problem"], val_scores[n]["roc_auc"]),
    )
    print(f"\nBest model on val: {best_name}")

    # Refit on train + val for the final test evaluation
    X_full = np.concatenate([Xtr, Xva], axis=0)
    y_full = np.concatenate([ytr, yva], axis=0)
    final_model = candidates[best_name]  # re-instantiated pipeline (fresh)
    final_model.fit(X_full, y_full)

    test_metrics = evaluate(final_model, Xte, yte, "test")
    print("\nTest metrics:")
    for k, v in test_metrics.items():
        if k == "confusion_matrix":
            print(f"  {k}: {v}  (rows=true, cols=pred; idx 0=normal,1=problem)")
        else:
            print(f"  {k}: {v}")
    print("\nTest classification report:")
    pred = final_model.predict(Xte)
    print(classification_report(yte, pred,
                                target_names=["normal", "problem"], digits=3))

    # Per-defect-type recall on test set
    test_paths = paths[te]
    test_subs = subs[te]
    proba = final_model.predict_proba(Xte)[:, 1]
    pred = (proba >= 0.5).astype(int)
    sub_summary = {}
    for s in sorted(set(test_subs)):
        idx = test_subs == s
        n = int(idx.sum())
        if n == 0:
            continue
        true = yte[idx]
        p = pred[idx]
        if (true == 1).all():  # problem types
            recall = float((p == 1).sum() / n)
            sub_summary[s] = {"count": n, "true_label": "problem",
                              "detected_as_problem": int((p == 1).sum()),
                              "recall": recall}
        else:
            tn = int((p == 0).sum())
            sub_summary[s] = {"count": n, "true_label": "normal",
                              "detected_as_normal": tn,
                              "specificity": float(tn / n)}
    print("\nPer-sub-class on test set:")
    for s, info in sub_summary.items():
        print(f"  {s}: {info}")

    # Persist artifacts
    joblib.dump(final_model, OUT_DIR / "classifier.joblib")
    with open(OUT_DIR / "metrics.json", "w") as fh:
        json.dump({
            "val_scores": val_scores,
            "best_model": best_name,
            "test_metrics": test_metrics,
            "per_sub_class_test": sub_summary,
            "feature_dim": int(X.shape[1]),
            "n_train": int(len(ytr)),
            "n_val": int(len(yva)),
            "n_test": int(len(yte)),
        }, fh, indent=2)
    print(f"\nSaved -> {OUT_DIR / 'classifier.joblib'}")
    print(f"Saved -> {OUT_DIR / 'metrics.json'}")


if __name__ == "__main__":
    main()
