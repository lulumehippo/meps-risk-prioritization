"""Evaluation metrics shared by the classification and expenditure stages."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             brier_score_loss, confusion_matrix, f1_score, fbeta_score,
                             log_loss, matthews_corrcoef, mean_absolute_error,
                             mean_squared_error, precision_score, r2_score, recall_score,
                             roc_auc_score)

THRESHOLD_GRID = np.arange(0.005, 0.801, 0.005)


def threshold_table(labels, p) -> pd.DataFrame:
    rows = []
    for t in THRESHOLD_GRID:
        pred = p >= t
        rows.append({"threshold": float(t),
                     "Precision": precision_score(labels, pred, zero_division=0),
                     "Recall": recall_score(labels, pred, zero_division=0),
                     "F1": f1_score(labels, pred, zero_division=0),
                     "F2": fbeta_score(labels, pred, beta=2, zero_division=0),
                     "Flagged_fraction": float(pred.mean()), "Flagged": int(pred.sum())})
    return pd.DataFrame(rows)


def select_threshold(labels, p):
    """Recall-oriented F2 threshold, chosen on validation data only."""
    tab = threshold_table(labels, p)
    chosen = tab.sort_values(["F2", "threshold"], ascending=[False, False]).iloc[0]
    return float(chosen.threshold), tab


def top_capacity(labels, p, fraction=0.1, weights=None) -> dict:
    labels = np.asarray(labels); p = np.asarray(p)
    w = np.ones(len(labels)) if weights is None else np.asarray(weights)
    k = int(np.ceil(len(labels) * fraction))
    idx = np.argsort(-p, kind="stable")[:k]
    precision = np.sum(w[idx] * labels[idx]) / np.sum(w[idx])
    recall = np.sum(w[idx] * labels[idx]) / np.sum(w * labels)
    prevalence = np.sum(w * labels) / np.sum(w)
    return {"Selected": k, "Cases": int(labels[idx].sum()), "Precision": float(precision),
            "Recall": float(recall), "Lift": float(precision / prevalence)}


def ece_score(labels, p, weights=None, bins=10) -> float:
    labels = np.asarray(labels); p = np.asarray(p)
    w = np.ones(len(labels)) if weights is None else np.asarray(weights)
    edges = np.unique(np.quantile(p, np.linspace(0, 1, bins + 1)))
    bin_id = np.searchsorted(edges[1:-1], p, side="right")
    error = 0.0
    for value in np.unique(bin_id):
        part = np.flatnonzero(bin_id == value)
        error += w[part].sum() / w.sum() * abs(np.average(labels[part], weights=w[part])
                                               - np.average(p[part], weights=w[part]))
    return float(error)


def classification_metrics(labels, p, threshold, weights=None) -> dict:
    pred = np.asarray(p) >= threshold
    tn, fp, fn, tp = confusion_matrix(labels, pred, labels=[0, 1], sample_weight=weights).ravel()
    top = top_capacity(labels, p, weights=weights)
    return {"AP": average_precision_score(labels, p, sample_weight=weights),
            "AUROC": roc_auc_score(labels, p, sample_weight=weights),
            "Brier": brier_score_loss(labels, p, sample_weight=weights),
            "LogLoss": log_loss(labels, p, sample_weight=weights),
            "ECE_10_quantile_bins": ece_score(labels, p, weights),
            "Accuracy": accuracy_score(labels, pred, sample_weight=weights),
            "Balanced_accuracy": balanced_accuracy_score(labels, pred, sample_weight=weights),
            "Precision": precision_score(labels, pred, sample_weight=weights, zero_division=0),
            "Recall": recall_score(labels, pred, sample_weight=weights, zero_division=0),
            "Specificity": tn / (tn + fp),
            "F1": f1_score(labels, pred, sample_weight=weights, zero_division=0),
            "F2": fbeta_score(labels, pred, beta=2, sample_weight=weights, zero_division=0),
            "MCC": matthews_corrcoef(labels, pred, sample_weight=weights),
            "Mean_predicted_risk": float(np.average(p, weights=weights)),
            "Observed_rate": float(np.average(labels, weights=weights)),
            "Top10_precision": top["Precision"], "Top10_recall": top["Recall"],
            "Top10_lift": top["Lift"]}


def regression_metrics(labels, p, weights=None) -> dict:
    labels = np.asarray(labels); p = np.maximum(np.asarray(p), 0)
    w = np.ones(len(labels)) if weights is None else np.asarray(weights)
    idx = np.argsort(-p, kind="stable")[:int(np.ceil(len(p) * 0.1))]
    return {"MAE": mean_absolute_error(labels, p, sample_weight=weights),
            "RMSE": float(np.sqrt(mean_squared_error(labels, p, sample_weight=weights))),
            "R2": r2_score(labels, p, sample_weight=weights),
            "RMSLE": float(np.sqrt(mean_squared_error(np.log1p(labels), np.log1p(p),
                                                      sample_weight=weights))),
            "Predicted_to_actual_total": float(np.sum(w * p) / np.sum(w * labels)),
            "Top10_spending_capture": float(np.sum(w[idx] * labels[idx]) / np.sum(w * labels))}


def household_clusters(groups) -> list:
    """Row indices per household, in order of first appearance (as in the report run)."""
    groups = np.asarray(groups)
    positions: dict = {}
    for i, g in enumerate(groups):
        positions.setdefault(g, []).append(i)
    return [np.asarray(v) for v in positions.values()]
