"""Next-year hospitalization: tune, select on validation, lock, evaluate on test."""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                             log_loss, precision_recall_curve, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import RandomizedSearchCV, cross_val_predict

from .review50 import build_review_tables, write_review_outputs
from .config import LOCKED_CHOICES, SEED, SMALL_BASELINE_FEATURES, RunConfig
from .metrics import (classification_metrics, household_clusters, select_threshold,
                      threshold_table, top_capacity)
from .models import classifier_specs, fit_or_resume, pipe
from .utils import log, save_table

SOFT_VOTE = "Soft voting (CV top 3)"


def logit_feature(p):
    p = np.clip(np.asarray(p), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


class RiskPredictor:
    """The frozen prediction rule: mean of member probabilities, optional sigmoid calibration."""

    def __init__(self, members: dict, calibrator=None):
        self.members = members
        self.calibrator = calibrator

    def raw(self, X):
        return np.mean([m.predict_proba(X)[:, 1] for m in self.members.values()], axis=0)

    def predict(self, X):
        p = self.raw(X)
        if self.calibrator is not None:
            p = self.calibrator.predict_proba(logit_feature(p))[:, 1]
        return p


def run_classification(cfg: RunConfig, cohort: dict, splits: dict) -> dict:
    X, y, pooled = cohort["X"], cohort["y"], cohort["pooled"]
    tr, va, te = (splits["indices"][k] for k in ["train", "validation", "test"])
    X_train, X_val, X_test = X.iloc[tr], X.iloc[va], X.iloc[te]
    y_train, y_val, y_test = y.iloc[tr], y.iloc[va], y.iloc[te]
    tuning_cv = splits["tuning_cv"]
    T = cfg.tables

    # ---------------------------------------------------------------- tuning
    searches, cv_rows, val_probs, fitted = {}, [], {}, {}
    for name, (estimator, space) in classifier_specs(cfg).items():
        start = time.time()
        search = RandomizedSearchCV(
            estimator, space, n_iter=cfg.search_iter_classification,
            scoring={"AP": "average_precision", "AUROC": "roc_auc", "LogLoss": "neg_log_loss"},
            refit="AP", cv=tuning_cv, n_jobs=1, random_state=SEED, return_train_score=True,
            error_score="raise", verbose=0)
        search = fit_or_resume(cfg, search, X_train, y_train, "classification_" + name)
        searches[name] = search
        fitted[name] = search.best_estimator_
        val_probs[name] = search.predict_proba(X_val)[:, 1]
        i, r = search.best_index_, search.cv_results_
        cv_rows.append({"Model": name, "Train_CV_AP": r["mean_test_AP"][i],
                        "Train_CV_AP_SD": r["std_test_AP"][i], "Train_CV_AUROC": r["mean_test_AUROC"][i],
                        "Fit_AP": r["mean_train_AP"][i],
                        "CV_AP_optimism_gap": r["mean_train_AP"][i] - r["mean_test_AP"][i],
                        "Candidates": len(r["params"]), "Seconds": time.time() - start,
                        "Best_params": json.dumps(search.best_params_, default=str)})
        save_table(pd.DataFrame(r), T / "search" / f"{name.replace(' ', '_')}_classification_search.csv")
        log(name, "CV AP", round(search.best_score_, 4))
    tuning = pd.DataFrame(cv_rows).sort_values("Train_CV_AP", ascending=False)
    save_table(tuning, T / "classification_tuning_summary.csv")

    # ------------------------------------------- validation comparison
    top3 = tuning.head(3).Model.tolist()
    val_probs[SOFT_VOTE] = np.mean([val_probs[n] for n in top3], axis=0)
    small = pipe(LogisticRegression(max_iter=3000), SMALL_BASELINE_FEATURES).fit(X_train, y_train)
    fitted["Small logistic baseline"] = small
    val_probs["Small logistic baseline"] = small.predict_proba(X_val)[:, 1]
    val_probs["Prevalence baseline"] = np.full(len(y_val), y_train.mean())
    validation = pd.DataFrame([{
        "Model": n, "Validation_AP": average_precision_score(y_val, p),
        "Validation_AUROC": roc_auc_score(y_val, p), "Validation_Brier": brier_score_loss(y_val, p),
        "Validation_LogLoss": log_loss(y_val, p)} for n, p in val_probs.items()])
    validation = validation.sort_values("Validation_AP", ascending=False).reset_index(drop=True)
    save_table(validation, T / "classification_validation.csv")
    fresh_winner = validation.iloc[0].Model
    if fresh_winner == "Prevalence baseline":
        raise RuntimeError("No model beats the prevalence baseline; check the data.")

    winner = fresh_winner
    if cfg.use_locked_choices:
        winner = LOCKED_CHOICES["classifier"]
        if winner not in val_probs:
            raise RuntimeError(f"Locked classifier {winner!r} was not fitted. Use --reselect.")
        if fresh_winner != winner:
            log(f"WARNING: fresh validation winner is {fresh_winner!r}; keeping locked {winner!r}.")
    members = top3 if winner == SOFT_VOTE else [winner]

    # ------------------------------------------------ calibration check
    oof = np.mean([cross_val_predict(clone(fitted[n]), X_train, y_train, cv=tuning_cv,
                                     method="predict_proba", n_jobs=1)[:, 1] for n in members], axis=0)
    calibrator = LogisticRegression(C=1000, max_iter=2000).fit(logit_feature(oof), y_train)
    raw_val = val_probs[winner]
    sigmoid_val = calibrator.predict_proba(logit_feature(raw_val))[:, 1]
    fresh_calibration = bool(brier_score_loss(y_val, sigmoid_val) < brier_score_loss(y_val, raw_val))
    use_calibration = LOCKED_CHOICES["calibration"] if cfg.use_locked_choices else fresh_calibration
    save_table(pd.DataFrame([
        {"version": "raw", "Validation_Brier": brier_score_loss(y_val, raw_val),
         "Validation_LogLoss": log_loss(y_val, raw_val)},
        {"version": "training OOF sigmoid", "Validation_Brier": brier_score_loss(y_val, sigmoid_val),
         "Validation_LogLoss": log_loss(y_val, sigmoid_val)}]), T / "calibration_validation.csv")
    predictor = RiskPredictor({n: fitted[n] for n in members}, calibrator if use_calibration else None)
    val_p = predictor.predict(X_val)

    # --------------------------------------------- threshold (validation)
    fresh_threshold, val_thresholds = select_threshold(y_val, val_p)
    save_table(val_thresholds, T / "validation_thresholds.csv")
    fresh_small_threshold, _ = select_threshold(y_val, val_probs["Small logistic baseline"])
    threshold, small_threshold = fresh_threshold, fresh_small_threshold
    if cfg.use_locked_choices:
        # Keep the exact grid value when it equals the locked one (avoids 0.09 vs 0.0900...01).
        threshold = fresh_threshold if abs(fresh_threshold - LOCKED_CHOICES["threshold"]) < 1e-9 \
            else LOCKED_CHOICES["threshold"]
        small_threshold = fresh_small_threshold if abs(
            fresh_small_threshold - LOCKED_CHOICES["small_baseline_threshold"]) < 1e-9 \
            else LOCKED_CHOICES["small_baseline_threshold"]
    locked = {"classifier": winner, "members": members, "calibration": bool(use_calibration),
              "threshold": threshold, "small_baseline_threshold": small_threshold,
              "selection_metric": "validation average precision", "seed": SEED,
              "used_locked_choices": cfg.use_locked_choices,
              "fresh_selection": {"classifier": fresh_winner, "calibration": fresh_calibration,
                                  "threshold": fresh_threshold,
                                  "small_baseline_threshold": fresh_small_threshold}}
    log("Frozen classifier:", winner, "| calibrated:", use_calibration, "| threshold:", round(threshold, 4))

    # ------------------------------------------------------- test (once)
    test_p = predictor.predict(X_test)
    small_test = small.predict_proba(X_test)[:, 1]
    prevalence = np.full(len(y_test), y_train.mean())
    test_table = pd.DataFrame([
        {"Model": winner, "Threshold": threshold, **classification_metrics(y_test, test_p, threshold)},
        {"Model": "Small logistic baseline", "Threshold": small_threshold,
         **classification_metrics(y_test, small_test, small_threshold)},
        {"Model": "Prevalence baseline", "Threshold": 0.5,
         **classification_metrics(y_test, prevalence, 0.5)}])
    save_table(test_table, T / "classification_test.csv")
    cm = confusion_matrix(y_test, test_p >= threshold, labels=[0, 1])
    cm_df = pd.DataFrame(cm, index=["Actual no", "Actual yes"], columns=["Predicted no", "Predicted yes"])
    save_table(cm_df, T / "confusion_matrix.csv", index=True)

    capacity = pd.DataFrame([{"Fraction": f, **top_capacity(y_test, test_p, f)} for f in [0.05, 0.1, 0.2]])
    save_table(capacity, T / "capacity_test.csv")

    # Fixed review list of 50 people: model vs simple baseline vs random picks, with plain-language
    # tables, a household-bootstrap interval for the gap, other list sizes, and one figure.
    meta = pooled.iloc[te].reset_index(drop=True)
    review = build_review_tables(y_test, test_p, small_test, meta.DUID.to_numpy(), winner)
    write_review_outputs(review, T, cfg.figures)
    curve_rows = []
    for f in np.round(np.arange(0.01, 1.0001, 0.01), 2):
        for name, p in [(winner, test_p), ("Small logistic baseline", small_test)]:
            curve_rows.append({"Model": name, "Fraction": f, **top_capacity(y_test, p, f)})
    save_table(pd.DataFrame(curve_rows), T / "capacity_curve_test.csv")

    all5 = meta.ALL5RDS.eq(1).to_numpy()
    sensitivity = pd.DataFrame([
        {"Analysis": "Unweighted test", **classification_metrics(y_test, test_p, threshold)},
        {"Analysis": "LONGWT weighted", **classification_metrics(y_test, test_p, threshold, meta.LONGWT)},
        {"Analysis": "ALL5RDS evaluation subset",
         **classification_metrics(y_test.to_numpy()[all5], test_p[all5], threshold)}])
    save_table(sensitivity, T / "classification_sensitivity.csv")

    # Curves for the dashboard (test data, descriptive)
    roc_rows, pr_rows = [], []
    for name, p in [(winner, test_p), ("Small logistic baseline", small_test)]:
        fpr, tpr, thr = roc_curve(y_test, p)
        roc_rows.append(pd.DataFrame({"Model": name, "FPR": fpr, "TPR": tpr, "Threshold": thr}))
        pr, rc, thr = precision_recall_curve(y_test, p)
        pr_rows.append(pd.DataFrame({"Model": name, "Precision": pr, "Recall": rc,
                                     "Threshold": np.append(thr, np.nan)}))
    save_table(pd.concat(roc_rows), T / "roc_curve_test.csv")
    save_table(pd.concat(pr_rows), T / "pr_curve_test.csv")
    cal_rows = []
    for name, p in [("Raw", predictor.raw(X_test)), ("Selected probability version", test_p)]:
        obs, mean = calibration_curve(y_test, p, n_bins=8, strategy="quantile")
        cal_rows.append(pd.DataFrame({"Version": name, "Mean_predicted": mean, "Observed_rate": obs}))
    save_table(pd.concat(cal_rows), T / "calibration_curve_test.csv")
    save_table(threshold_table(y_test.to_numpy(), test_p), T / "threshold_curve_test_descriptive.csv")

    # Subgroups (audit only; RACETHX is NOT a predictor)
    audit = meta[["SEX", "RACETHX", "SOURCE_PANEL", "AGEY1X"]].copy()
    audit["Age_group"] = pd.cut(audit.AGEY1X, [17, 34, 49, 64, 120], labels=["18-34", "35-49", "50-64", "65+"])
    audit["y"], audit["p"] = y_test.to_numpy(), test_p
    sub_rows = []
    for field in ["SEX", "RACETHX", "SOURCE_PANEL", "Age_group"]:
        for group, part in audit.groupby(field, observed=True):
            entry = {"Field": field, "Group": str(group), "N": len(part), "Cases": int(part.y.sum()),
                     "Observed_rate": part.y.mean(), "Mean_predicted": part.p.mean()}
            if part.y.nunique() == 2:
                entry.update({"AP": average_precision_score(part.y, part.p),
                              "AUROC": roc_auc_score(part.y, part.p),
                              "Recall": recall_score(part.y, part.p >= threshold, zero_division=0),
                              "Precision": precision_score(part.y, part.p >= threshold, zero_division=0),
                              "Brier": brier_score_loss(part.y, part.p)})
            sub_rows.append(entry)
    save_table(pd.DataFrame(sub_rows), T / "subgroup_test.csv")

    # Household bootstrap (models fixed)
    rng = np.random.default_rng(SEED + 3)
    clusters = household_clusters(splits["groups"].iloc[te].reset_index(drop=True).to_numpy())
    yt = y_test.to_numpy()
    boot = []
    for b in range(cfg.n_bootstrap):
        if b % 100 == 0:
            log("Classification bootstrap", b, "/", cfg.n_bootstrap)
        idx = np.concatenate([clusters[j] for j in rng.integers(0, len(clusters), len(clusters))])
        if np.unique(yt[idx]).size < 2:
            continue
        pred = test_p[idx] >= threshold
        top = top_capacity(yt[idx], test_p[idx])
        boot.append({"AP": average_precision_score(yt[idx], test_p[idx]),
                     "AUROC": roc_auc_score(yt[idx], test_p[idx]),
                     "Brier": brier_score_loss(yt[idx], test_p[idx]),
                     "Recall": recall_score(yt[idx], pred, zero_division=0),
                     "Precision": precision_score(yt[idx], pred, zero_division=0),
                     "Top10_recall": top["Recall"], "Top10_precision": top["Precision"],
                     "AP_gain_vs_small_baseline": average_precision_score(yt[idx], test_p[idx])
                     - average_precision_score(yt[idx], small_test[idx]),
                     "AUROC_gain_vs_small_baseline": roc_auc_score(yt[idx], test_p[idx])
                     - roc_auc_score(yt[idx], small_test[idx])})
    boot = pd.DataFrame(boot)
    point = classification_metrics(y_test, test_p, threshold)
    point.update({"AP_gain_vs_small_baseline": point["AP"] - average_precision_score(y_test, small_test),
                  "AUROC_gain_vs_small_baseline": point["AUROC"] - roc_auc_score(y_test, small_test)})
    ci = pd.DataFrame([{"Metric": c, "Estimate": point[c], "Lower_95": boot[c].quantile(.025),
                        "Upper_95": boot[c].quantile(.975)} for c in boot.columns])
    save_table(ci, T / "classification_bootstrap_CI.csv")

    # Predictions for every eligible adult (train rows are in-sample!)
    risk_all = predictor.predict(X)
    baseline_all = small.predict_proba(X)[:, 1]

    return {"predictor": predictor, "small_baseline": small, "locked": locked,
            "threshold": threshold, "test_p": test_p, "small_test": small_test,
            "risk_all": risk_all, "baseline_all": baseline_all, "test_table": test_table,
            "capacity": capacity, "confusion": cm, "ci": ci, "validation": validation,
            "tuning": tuning, "val_thresholds": val_thresholds, "clusters": clusters,
            "searches": searches}
