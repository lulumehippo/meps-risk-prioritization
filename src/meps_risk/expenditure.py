"""Next-year total expenditure: tune, select by validation MAE and RMSE, evaluate."""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import RandomizedSearchCV

from .config import LOCKED_CHOICES, SEED, RunConfig
from .metrics import regression_metrics
from .models import fit_or_resume, regressor_specs
from .utils import log, save_table

BASELINES = ["Training median", "Training mean", "Prior-year spending"]


def run_expenditure(cfg: RunConfig, cohort: dict, splits: dict, clusters: list) -> dict:
    X, cost, pooled = cohort["X"], cohort["cost"], cohort["pooled"]
    tr, va, te = (splits["indices"][k] for k in ["train", "validation", "test"])
    X_train, X_val = X.iloc[tr], X.iloc[va]
    c_train, c_val, c_test = cost.iloc[tr], cost.iloc[va], cost.iloc[te]
    T = cfg.tables

    rows, models, searches = [], {}, {}
    for name, (estimator, space) in regressor_specs(cfg).items():
        start = time.time()
        search = RandomizedSearchCV(
            estimator, space, n_iter=cfg.search_iter_regression,
            scoring={"MAE": "neg_mean_absolute_error", "RMSE": "neg_root_mean_squared_error", "R2": "r2"},
            refit="MAE", cv=splits["tuning_cv"], n_jobs=1, random_state=SEED,
            return_train_score=True, error_score="raise", verbose=0)
        search = fit_or_resume(cfg, search, X_train, c_train, "regression_" + name)
        searches[name] = search
        results = search.cv_results_
        save_table(pd.DataFrame(results), T / "search" / f"{name.replace(' ', '_')}_regression_search.csv")
        for objective in ["MAE", "RMSE"]:
            i = int(np.argmax(results["mean_test_" + objective]))
            label, params = f"{name} | CV-{objective}", results["params"][i]
            model = search.best_estimator_ if i == search.best_index_ else \
                clone(estimator).set_params(**params).fit(X_train, c_train)
            models[label] = model
            p = np.maximum(model.predict(X_val), 0)
            rows.append({"Model": label, "Training_CV_MAE": -results["mean_test_MAE"][i],
                         "Training_CV_RMSE": -results["mean_test_RMSE"][i],
                         **{"Validation_" + k: v for k, v in regression_metrics(c_val, p).items()},
                         "Best_params": json.dumps(params, default=str)})
        log("Regression", name, "seconds", round(time.time() - start, 1))

    def baseline(name, idx):
        if name == "Training median":
            return np.full(len(idx), c_train.median())
        if name == "Training mean":
            return np.full(len(idx), c_train.mean())
        return pooled.TOTEXPY1.iloc[idx].to_numpy(float)

    for name in BASELINES:
        rows.append({"Model": name, **{"Validation_" + k: v for k, v in
                                       regression_metrics(c_val, baseline(name, va)).items()}})
    validation = pd.DataFrame(rows).sort_values("Validation_MAE").reset_index(drop=True)
    save_table(validation, T / "regression_validation.csv")
    fresh_mae = validation.iloc[0].Model
    fresh_rmse = validation.sort_values("Validation_RMSE").iloc[0].Model
    mae_winner, rmse_winner = fresh_mae, fresh_rmse
    if cfg.use_locked_choices:
        mae_winner = LOCKED_CHOICES["regression_MAE_winner"]
        rmse_winner = LOCKED_CHOICES["regression_RMSE_winner"]
        for chosen, fresh in [(mae_winner, fresh_mae), (rmse_winner, fresh_rmse)]:
            if chosen not in models:
                raise RuntimeError(f"Locked cost model {chosen!r} was not fitted. Use --reselect.")
            if chosen != fresh:
                log(f"WARNING: fresh validation choice {fresh!r}; keeping locked {chosen!r}.")
    log("Cost models: MAE role ->", mae_winner, "| RMSE role ->", rmse_winner)

    def predict(name, idx):
        if name in BASELINES:
            return baseline(name, idx)
        return np.maximum(models[name].predict(X.iloc[idx]), 0)

    roles = {"MAE-selected": mae_winner, "RMSE-selected": rmse_winner}
    preds = {}
    test_rows = []
    for name in dict.fromkeys([mae_winner, rmse_winner] + BASELINES):
        preds[name] = predict(name, te)
        role = ", ".join(r for r, n in roles.items() if n == name) or "baseline"
        test_rows.append({"Model": name, "Role": role, **regression_metrics(c_test, preds[name])})
    test_table = pd.DataFrame(test_rows)
    save_table(test_table, T / "regression_test.csv")
    weights = pooled.LONGWT.iloc[te].to_numpy()
    save_table(pd.DataFrame([{"Model": n, **regression_metrics(c_test, preds[n], weights)}
                             for n in dict.fromkeys(roles.values())]), T / "regression_weighted_test.csv")

    # Household bootstrap
    ct = c_test.to_numpy()
    rng = np.random.default_rng(SEED + 3)
    boot = []
    for b in range(cfg.n_bootstrap):
        if b % 100 == 0:
            log("Expenditure bootstrap", b, "/", cfg.n_bootstrap)
        idx = np.concatenate([clusters[j] for j in rng.integers(0, len(clusters), len(clusters))])
        for name in dict.fromkeys(roles.values()):
            boot.append({"Model": name, **regression_metrics(ct[idx], preds[name][idx])})
    boot = pd.DataFrame(boot)
    ci_rows = []
    for name in boot.Model.unique():
        point = regression_metrics(c_test, preds[name])
        for metric in ["MAE", "RMSE", "R2", "Predicted_to_actual_total", "Top10_spending_capture"]:
            vals = boot.loc[boot.Model == name, metric]
            ci_rows.append({"Model": name, "Metric": metric, "Estimate": point[metric],
                            "Lower_95": vals.quantile(.025), "Upper_95": vals.quantile(.975)})
    save_table(pd.DataFrame(ci_rows), T / "regression_bootstrap_CI.csv")

    # Dashboard curves
    deciles, concentration = [], []
    for role, name in roles.items():
        p = preds[name]
        order = np.argsort(p, kind="stable")
        for d, part in enumerate(np.array_split(order, 10), start=1):
            deciles.append({"Role": role, "Model": name, "Decile": d, "N": len(part),
                            "Mean_predicted": p[part].mean(), "Mean_actual": ct[part].mean()})
        ranked = np.argsort(-p, kind="stable")
        share = np.cumsum(ct[ranked]) / ct.sum()
        for f in np.round(np.arange(0.01, 1.0001, 0.01), 2):
            k = int(np.ceil(len(p) * f))
            concentration.append({"Role": role, "Model": name, "Fraction": f,
                                  "Spending_captured": share[k - 1]})
    save_table(pd.DataFrame(deciles), T / "cost_decile_calibration_test.csv")
    save_table(pd.DataFrame(concentration), T / "spending_concentration_test.csv")

    all_idx = np.arange(len(X))
    cost_all = {role: predict(name, all_idx) for role, name in roles.items()}
    return {"models": {n: models[n] for n in dict.fromkeys(roles.values())}, "roles": roles,
            "fresh_selection": {"MAE": fresh_mae, "RMSE": fresh_rmse},
            "test_table": test_table, "test_preds": preds, "cost_all": cost_all,
            "validation": validation}
