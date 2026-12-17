"""Step 4: charts and tables for the report and presentation (saved in reports/figures)."""
import json
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import ConfusionMatrixDisplay, precision_recall_curve, roc_curve  # noqa: E402

from .predict import check_url, load_model  # noqa: E402

FIG = Path("reports/figures")
plt.rcParams.update({"figure.dpi": 150, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
BLUE, ORANGE, GREEN, GREY = "#2563eb", "#f59e0b", "#16a34a", "#9ca3af"


def comparison_chart():
    r = json.load(open("reports/model_comparison.json"))
    r = [x for x in r if not x["model"].startswith("Dummy")]
    names = [f"{x['model']}\n[{x['features'][0]}]" for x in r]
    y = np.arange(len(r))
    fig, ax = plt.subplots(figsize=(9, 6.5))
    for i, (k, c, lab) in enumerate([("validation", BLUE, "Validation (unseen websites)"),
                                     ("hannousse", ORANGE, "Other dataset (Hannousse 2021)"),
                                     ("fresh_dec2026", GREEN, "Fresh links (Dec 2026)")]):
        ax.barh(y + (i - 1) * 0.27, [x[k]["f1"] for x in r], 0.27, color=c, label=lab)
    ax.set_yticks(y, names, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("F1 score (higher is better)")
    ax.set_title("Algorithm comparison (A = hand-made features, B = character n-grams, C = both)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.09), ncol=3, fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "model_comparison.png")
    pd.DataFrame([{"model": x["model"], "features": x["features"], "train_s": x["train_seconds"],
                   **{f"{k}_f1": x[k]["f1"] for k in ("validation", "hannousse", "fresh_dec2026", "rwanda")},
                   "val_recall": x["validation"]["recall"], "val_fpr": x["validation"]["false_positive_rate"],
                   "val_roc_auc": x["validation"].get("roc_auc")} for x in r]).to_csv("reports/model_comparison.csv", index=False)


def final_charts():
    res = json.load(open("reports/final_results.json"))
    scores = joblib.load("data/processed/final_scores.joblib")
    thr = res["thresholds"]["decision"]
    y, s = scores["test (unseen websites)"]

    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay.from_predictions(y, (s >= thr).astype(int), display_labels=["Safe", "Malicious"],
                                            cmap="Blues", values_format=",", ax=ax, colorbar=False)
    ax.set_title("Final model - test set (84,272 URLs)")
    fig.tight_layout()
    fig.savefig(FIG / "confusion_matrix_test.png")

    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for (name, (yy, ss)), c in zip(scores.items(), [BLUE, "#1e3a8a", ORANGE, GREEN, "#dc2626"]):
        f, t, _ = roc_curve(yy, ss)
        p, r, _ = precision_recall_curve(yy, ss)
        axes[0].plot(f, t, color=c, label=f"{name} (AUC {res['sets'][name].get('roc_auc', 0):.3f})")
        axes[1].plot(r, p, color=c, label=name)
    axes[0].plot([0, 1], [0, 1], "--", color=GREY)
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate (recall)", title="ROC curve")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision-Recall curve", ylim=(0.5, 1.01))
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "roc_pr_curves.png")

    imp = list(res["feature_importance_gain"].items())[:15]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh([k for k, _ in imp][::-1], [v / 1e3 for _, v in imp][::-1], color=BLUE)
    ax.set(xlabel="Importance (total gain, thousands)", title="What the final model relies on most")
    fig.tight_layout()
    fig.savefig(FIG / "feature_importance.png")

    sets = res["sets"]
    names = list(sets)
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(names))
    for i, (k, c, lab) in enumerate([("recall", GREEN, "Scams caught (recall)"), ("precision", BLUE, "Precision"),
                                     ("false_positive_rate", "#dc2626", "Safe links wrongly flagged (FPR)")]):
        b = ax.bar(x + (i - 1) * 0.27, [sets[n][k] for n in names], 0.27, color=c, label=lab)
        ax.bar_label(b, fmt="%.2f", fontsize=7)
    ax.set_xticks(x, [n.replace(" (", "\n(") for n in names], fontsize=8)
    ax.set_ylim(0, 1.12)
    ax.set_title("Final model results on every test set")
    ax.legend(fontsize=8, ncol=3, loc="upper center")
    fig.tight_layout()
    fig.savefig(FIG / "final_results_by_set.png")


def rwanda_table():
    load_model()
    rw = pd.read_csv("data/rwanda_test_set.csv")
    rows = []
    for u, lab, note in rw[["url", "label", "note"]].itertuples(index=False):
        m, a = check_url(u, use_allowlist=False), check_url(u)
        rows.append({"url": u, "true_label": "scam" if lab else "safe", "note": note, "model_score": m["risk_score"],
                     "model_verdict": m["verdict"], "with_allowlist": a["verdict"], "reasons": "; ".join(a["reasons"])})
    pd.DataFrame(rows).to_csv("reports/rwanda_predictions.csv", index=False)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    comparison_chart()
    final_charts()
    rwanda_table()
