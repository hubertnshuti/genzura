"""Step 3: train the chosen model on the FULL training split, pick thresholds, test once, save.

Chosen model (see reports/model_comparison.json): "LightGBM + n-gram score"
  stage 1: Logistic Regression on character n-grams -> a text score (0..1)
  stage 2: LightGBM on the 34 hand-made features + that text score -> final probability
"""
import json

import joblib
import lightgbm as lgb
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve, roc_curve
from sklearn.model_selection import GroupKFold, cross_val_predict

from .features import FEATURE_NAMES
from .modeling import SEED, GenzuraModel, X_feat, grouped_split, load, metrics, text_vectorizer


def _threshold_at_fpr(y, s, max_fpr):
    fpr, _, thr = roc_curve(y, s)
    ok = np.where(fpr <= max_fpr)[0]
    return float(thr[ok[-1]])


def _threshold_at_recall(y, s, min_recall):
    _, rec, thr = precision_recall_curve(y, s)
    ok = np.where(rec[:-1] >= min_recall)[0]
    return float(thr[ok[-1]])


def _best_f1_threshold(y, s):
    p, r, thr = precision_recall_curve(y, s)
    f1 = 2 * p * r / np.maximum(p + r, 1e-9)
    return float(thr[np.argmax(f1[:-1])])


def main():
    pool = load("train_pool")
    train, val, test = grouped_split(pool)
    print("split sizes", len(train), len(val), len(test), flush=True)
    y = train.label.to_numpy()

    vec = text_vectorizer().fit(train.url)
    T = vec.transform(train.url)
    text_lr = LogisticRegression(max_iter=1000, C=4, solver="liblinear")
    # Out-of-fold text scores: stage 2 must learn from scores the text model produced on URLs it did NOT see.
    oof = cross_val_predict(text_lr, T, y, groups=train.domain, cv=GroupKFold(3), method="predict_proba")[:, 1]
    text_lr.fit(T, y)
    print("text model done", flush=True)

    booster = lgb.LGBMClassifier(n_estimators=600, learning_rate=0.05, num_leaves=63,
                                 verbose=-1, random_state=SEED)
    booster.fit(np.column_stack([X_feat(train), oof]), y)

    model = GenzuraModel(vec, text_lr, booster, {})
    sv = model.predict_proba(val)
    yv = val.label.to_numpy()
    model.thresholds = {
        "decision": _best_f1_threshold(yv, sv),          # main yes/no cutoff (best F1 on validation)
        "dangerous": _threshold_at_fpr(yv, sv, 0.01),     # >= this: <=1% of safe links get here
        "suspicious": _threshold_at_recall(yv, sv, 0.95),  # >= this: catches 95% of scams
    }
    print("thresholds", model.thresholds, flush=True)

    results = {"split_sizes": {"train": len(train), "validation": len(val), "test": len(test)},
               "thresholds": model.thresholds, "sets": {}}
    scores = {}
    for name, df in {"validation": val, "test (unseen websites)": test, "hannousse (other source)": load("ext_hannousse"),
                     "fresh Dec 2026 feeds": load("ext_fresh"), "rwanda": load("ext_rwanda")}.items():
        s = model.predict_proba(df)
        scores[name] = (df.label.to_numpy(), s)
        results["sets"][name] = metrics(df.label.to_numpy(), s, model.thresholds["decision"])
        print(name, results["sets"][name], flush=True)

    imp = dict(zip(model.feature_names, booster.booster_.feature_importance("gain").round(1).tolist()))
    results["feature_importance_gain"] = dict(sorted(imp.items(), key=lambda kv: -kv[1]))
    json.dump(results, open("reports/final_results.json", "w"), indent=2)
    joblib.dump(scores, "data/processed/final_scores.joblib")
    joblib.dump(model, "models/genzura_model.joblib", compress=3)


if __name__ == "__main__":
    main()
