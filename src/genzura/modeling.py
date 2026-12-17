"""Shared pieces: data splits, text vectorizer, metrics."""
import time
from datetime import date

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline

from .features import FEATURE_NAMES

SEED = 42


def load(name):
    return pd.read_parquet(f"data/processed/{name}.parquet")


def grouped_split(df):
    """80% train / 10% validation / 10% test, keeping every website (registered domain) on ONE side.

    Without this, URLs from the same scam site land in both train and test, and the
    model just memorises the site name: scores look great but mean nothing.
    """
    g1 = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    tr, rest = next(g1.split(df, groups=df.domain))
    rest_df = df.iloc[rest]
    g2 = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=SEED)
    va, te = next(g2.split(rest_df, groups=rest_df.domain))
    return df.iloc[tr], rest_df.iloc[va], rest_df.iloc[te]


def text_vectorizer():
    """Character n-grams (3 to 5 letters) of the URL, e.g. 'ver','veri','verif'.

    Hashing keeps memory and model size fixed (2^20 columns), TF-IDF down-weights
    patterns that appear everywhere (like '.com').
    """
    return make_pipeline(
        HashingVectorizer(analyzer="char", ngram_range=(3, 5), n_features=2**20,
                          alternate_sign=False, norm=None, dtype=np.float32),
        TfidfTransformer(sublinear_tf=True),
    )


def X_feat(df):
    return df[FEATURE_NAMES].to_numpy(np.float32)


def metrics(y, score, threshold=0.5):
    pred = (score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    out = {
        "accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred), "f1": f1_score(y, pred),
        "false_positive_rate": fp / max(fp + tn, 1), "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
    }
    if len(set(y)) > 1 and len(set(np.round(score, 6))) > 2:
        out["roc_auc"] = roc_auc_score(y, score)
        out["pr_auc"] = average_precision_score(y, score)
    return {k: (round(float(v), 4) if isinstance(v, float) else v) for k, v in out.items()}


def timed(fn, *a):
    t = time.time()
    r = fn(*a)
    return r, time.time() - t


class GenzuraModel:
    """Everything needed to score a URL, saved as one file."""

    def __init__(self, vec, text_lr, booster, thresholds):
        self.vec, self.text_lr, self.booster, self.thresholds = vec, text_lr, booster, thresholds
        self.feature_names = FEATURE_NAMES + ["text_score"]
        self.version = f"1.0.0 ({date.today().isoformat()})"

    def stack(self, df):
        text = self.text_lr.predict_proba(self.vec.transform(df.url))[:, 1]
        return np.column_stack([X_feat(df), text])

    def predict_proba(self, df):
        return self.booster.predict_proba(self.stack(df))[:, 1]
