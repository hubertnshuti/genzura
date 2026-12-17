"""Step 2: compare algorithms fairly, on the same data, and record everything.

Every model trains on the same 200,000-URL sample of the training split and is
scored on: the validation split (unseen websites), and on three test sets from
completely different sources. Choosing on validation + external sets (never the
final test split) keeps the final test honest.
"""
import json
import warnings

import lightgbm as lgb
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from .modeling import SEED, X_feat, grouped_split, load, metrics, text_vectorizer, timed

warnings.filterwarnings("ignore")
SAMPLE = 200_000


def rules_score(df):
    """Baseline without ML: flag if any classic red flag is present."""
    r = (df.brand_mismatch + df.has_ip + df.suspicious_tld + df.free_hosting + df.is_punycode
         + (df.n_suspicious_words >= 2) + df.brand_typosquat) > 0
    return r.astype(float).to_numpy()


def main():
    pool = load("train_pool")
    train, val, _test = grouped_split(pool)
    tr = train.sample(SAMPLE, random_state=SEED)
    evalsets = {"validation": val, "hannousse": load("ext_hannousse"), "fresh_dec2026": load("ext_fresh"),
                "rwanda": load("ext_rwanda")}
    y = tr.label.to_numpy()

    feat_models = {
        "Dummy (always 'safe')": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "Naive Bayes (Gaussian)": GaussianNB(),
        "Decision Tree": DecisionTreeClassifier(random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=200, n_jobs=2, random_state=SEED),
        "LightGBM": lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=63, verbose=-1, random_state=SEED),
        "Neural Network (MLP)": make_pipeline(StandardScaler(), MLPClassifier((64, 32), early_stopping=True, random_state=SEED)),
    }
    text_models = {
        "Naive Bayes (Multinomial)": MultinomialNB(alpha=0.1),
        "Logistic Regression": LogisticRegression(max_iter=1000, C=4, solver="liblinear"),
        "Linear SVM": LinearSVC(C=0.5),
    }

    results = []

    def record(rep, name, model_scores, fit_s, latency_ms):
        row = {"features": rep, "model": name, "train_seconds": round(fit_s, 1), "ms_per_url": round(latency_ms, 3)}
        for k, s in model_scores.items():
            row[k] = metrics(evalsets[k].label.to_numpy(), s)
        results.append(row)
        print(rep, "|", name, "| val F1", row["validation"]["f1"], "| hannousse F1", row["hannousse"]["f1"],
              "| fresh F1", row["fresh_dec2026"]["f1"], flush=True)

    # Baseline: rules
    record("A: 34 hand-made features", "Rules only (no ML)", {k: rules_score(d) for k, d in evalsets.items()}, 0, 0)

    # A: hand-made features
    Xtr = X_feat(tr)
    for name, m in feat_models.items():
        _, fit_s = timed(m.fit, Xtr, y)
        scores, lat = {}, 0
        for k, d in evalsets.items():
            s, t = timed(m.predict_proba, X_feat(d))
            scores[k] = s[:, 1]
            if k == "validation":
                lat = 1000 * t / len(d)
        record("A: 34 hand-made features", name, scores, fit_s, lat)

    # B: character n-grams
    vec = text_vectorizer().fit(tr.url)
    Ttr = vec.transform(tr.url)
    Tev = {k: vec.transform(d.url) for k, d in evalsets.items()}
    for name, m in text_models.items():
        _, fit_s = timed(m.fit, Ttr, y)
        scores = {}
        for k in evalsets:
            if hasattr(m, "predict_proba"):
                scores[k] = m.predict_proba(Tev[k])[:, 1]
            else:
                scores[k] = 1 / (1 + np.exp(-m.decision_function(Tev[k])))
        _, t = timed(lambda: vec.transform(val.url[:20000]))
        record("B: character n-grams", name, scores, fit_s, 1000 * t / 20000)

    # C: both -> LightGBM on hand-made features + the n-gram model's score
    lr_text = LogisticRegression(max_iter=1000, C=4, solver="liblinear")
    oof = cross_val_predict(lr_text, Ttr, y, groups=tr.domain, cv=GroupKFold(3), method="predict_proba")[:, 1]
    lr_text.fit(Ttr, y)
    comb = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=63, verbose=-1, random_state=SEED)
    _, fit_s = timed(comb.fit, np.column_stack([Xtr, oof]), y)
    scores = {k: comb.predict_proba(np.column_stack([X_feat(d), lr_text.predict_proba(Tev[k])[:, 1]]))[:, 1]
              for k, d in evalsets.items()}
    record("C: both combined", "LightGBM + n-gram score", scores, fit_s, 0)

    json.dump(results, open("reports/model_comparison.json", "w"), indent=2)


if __name__ == "__main__":
    main()
