"""Static evaluation figures (same views as the report and slides)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from .config import RunConfig
from .metrics import top_capacity
from .utils import save_fig

BLUE, ORANGE = "#167d9a", "#b56647"
plt.rcParams.update({"figure.dpi": 125, "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 11})


def classification_figures(cfg: RunConfig, cls: dict, y_test) -> None:
    validation, tuning = cls["validation"], cls["tuning"]
    test_p, small_test, winner = cls["test_p"], cls["small_test"], cls["locked"]["classifier"]
    threshold, cm, tab = cls["threshold"], cls["confusion"], cls["val_thresholds"]
    raw_test = cls["predictor"].raw(cls["X_test"])

    rank = validation.sort_values("Validation_AP")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].barh(rank.Model, rank.Validation_AP, color=BLUE)
    axes[0].set(xlabel="Validation average precision", title="Model comparison on validation data")
    for i, v in enumerate(rank.Validation_AP):
        axes[0].text(v + .002, i, f"{v:.3f}", va="center", fontsize=8)
    axes[0].set_xlim(0, rank.Validation_AP.max() * 1.2)
    gap = tuning.sort_values("CV_AP_optimism_gap")
    axes[1].barh(gap.Model, gap.CV_AP_optimism_gap, color=ORANGE)
    axes[1].set(xlabel="Training AP minus cross-validated AP", title="Overfitting diagnostic (smaller is better)")
    fig.tight_layout(); save_fig(fig, cfg.figures / "00_validation_diagnostics.png")

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    pr, re, _ = precision_recall_curve(y_test, test_p)
    spr, sre, _ = precision_recall_curve(y_test, small_test)
    axes[0, 0].plot(re, pr, color=BLUE, label=f"{winner} (AP={average_precision_score(y_test, test_p):.3f})")
    axes[0, 0].plot(sre, spr, color=ORANGE, label="Small logistic baseline")
    axes[0, 0].axhline(np.mean(y_test), ls="--", color="grey")
    axes[0, 0].set(xlabel="Recall", ylabel="Precision", title="Held-out precision-recall"); axes[0, 0].legend(fontsize=8)
    fpr, tpr, _ = roc_curve(y_test, test_p)
    axes[0, 1].plot(fpr, tpr, color=BLUE, label=f"AUROC={roc_auc_score(y_test, test_p):.3f}")
    axes[0, 1].plot([0, 1], [0, 1], "--", color="grey")
    axes[0, 1].set(xlabel="False positive rate", ylabel="True positive rate", title="Held-out ROC"); axes[0, 1].legend()
    for label, pred in [("Raw", raw_test), ("Selected probability version", test_p)]:
        obs, mean = calibration_curve(y_test, pred, n_bins=8, strategy="quantile")
        axes[1, 0].plot(mean, obs, "o-", label=label)
    axes[1, 0].plot([0, .5], [0, .5], "--", color="grey")
    axes[1, 0].set(xlabel="Mean predicted risk", ylabel="Observed hospitalization rate",
                   title="Probability calibration", xlim=(0, .5), ylim=(0, .5)); axes[1, 0].legend(fontsize=8)
    fractions = np.arange(.05, 1.01, .05)
    capture = [top_capacity(y_test, test_p, f)["Recall"] for f in fractions]
    axes[1, 1].plot(fractions * 100, np.array(capture) * 100, color=BLUE)
    axes[1, 1].plot([0, 100], [0, 100], "--", color="grey")
    axes[1, 1].set(xlabel="Adults prioritized (%)", ylabel="Cases captured (%)",
                   title="Cumulative hospitalization-case capture")
    fig.tight_layout(); save_fig(fig, cfg.figures / "01_classification_evaluation.png", dpi=200)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    axes[0].imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        axes[0].text(j, i, str(v), ha="center", va="center", fontsize=14,
                     color="white" if v > cm.max() / 2 else "black")
    axes[0].set(xticks=[0, 1], yticks=[0, 1], xticklabels=["No", "Yes"], yticklabels=["No", "Yes"],
                xlabel="Predicted hospitalization", ylabel="Actual hospitalization",
                title=f"Locked threshold {threshold:.3f}")
    for col in ["Precision", "Recall", "F2"]:
        axes[1].plot(tab.threshold, tab[col], label="Validation " + col.lower())
    axes[1].axvline(threshold, ls="--", color="grey")
    axes[1].set(xlabel="Threshold", ylabel="Score", title="Validation threshold trade-off"); axes[1].legend(fontsize=8)
    fig.tight_layout(); save_fig(fig, cfg.figures / "02_threshold_and_confusion.png", dpi=200)


def expenditure_figures(cfg: RunConfig, exp: dict, c_test) -> None:
    ct = np.asarray(c_test)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for role, name in exp["roles"].items():
        pred = exp["test_preds"][name]
        parts = np.array_split(np.argsort(pred, kind="stable"), 10)
        axes[0].plot([pred[g].mean() for g in parts], [ct[g].mean() for g in parts], "o-",
                     label=f"{role}: {name}")
        ranked = np.argsort(-pred, kind="stable")
        axes[1].plot(np.arange(1, len(pred) + 1) / len(pred) * 100,
                     np.cumsum(ct[ranked]) / ct.sum() * 100, label=f"{role}: {name}")
    limit = axes[0].get_xlim()[1]
    axes[0].plot([0, limit], [0, limit], "--", color="grey")
    axes[0].set(xlabel="Mean predicted expenditure ($)", ylabel="Mean actual expenditure ($)",
                title="Expenditure by predicted-cost decile"); axes[0].legend(fontsize=7)
    axes[1].plot([0, 100], [0, 100], "--", color="grey")
    axes[1].set(xlabel="Adults prioritized (%)", ylabel="Actual spending captured (%)",
                title="Spending concentration"); axes[1].legend(fontsize=7)
    fig.tight_layout(); save_fig(fig, cfg.figures / "03_expenditure_evaluation.png", dpi=200)
