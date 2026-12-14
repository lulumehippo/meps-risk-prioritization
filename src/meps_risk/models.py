"""Model families, preprocessing pipelines and checkpointed hyperparameter search.

Search spaces, seeds and budgets are copied from the reported run.
"""
from __future__ import annotations

import hashlib
import json
import time

import catboost
import joblib
import lightgbm
import numpy as np
import pandas as pd
import sklearn
import xgboost
from catboost import CatBoostClassifier, CatBoostRegressor
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (ExtraTreesClassifier, ExtraTreesRegressor,
                              HistGradientBoostingClassifier, HistGradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier, XGBRegressor

from .config import CAT_FEATURES, FEATURES, NUMERIC, SEED, RunConfig
from .utils import log


class CloneableCatBoostClassifier(CatBoostClassifier):
    """CatBoost copies list params in __init__; this keeps cat_features through sklearn clone."""
    def __sklearn_clone__(self):
        return type(self)(**self.get_params(deep=False))


class CloneableCatBoostRegressor(CatBoostRegressor):
    def __sklearn_clone__(self):
        return type(self)(**self.get_params(deep=False))


def preprocess(columns):
    num = [c for c in columns if c in NUMERIC]
    cat = [c for c in columns if c in CAT_FEATURES]
    steps = []
    if num:
        steps.append(("num", Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                                       ("scale", StandardScaler())]), num))
    if cat:
        steps.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat))
    return ColumnTransformer(steps, remainder="drop")


def pipe(model, columns=FEATURES):
    return Pipeline([("prep", preprocess(columns)), ("model", model)])


def native_cat_pipe(model):
    prep = ColumnTransformer([("num", SimpleImputer(strategy="median"), NUMERIC),
                              ("cat", "passthrough", CAT_FEATURES)], remainder="drop")
    model.set_params(cat_features=list(range(len(NUMERIC), len(NUMERIC) + len(CAT_FEATURES))))
    return Pipeline([("prep", prep), ("model", model)])


def classifier_specs(cfg: RunConfig) -> dict:
    t = cfg.model_threads
    specs = {
        "Logistic regression": (pipe(LogisticRegression(max_iter=3000)), {
            "model__C": [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30],
            "model__class_weight": [None, "balanced"]}),
        "Random forest": (pipe(RandomForestClassifier(n_jobs=t, random_state=SEED)), {
            "model__n_estimators": [250, 450], "model__max_depth": [4, 7, 12, None],
            "model__min_samples_leaf": [5, 15, 30, 60], "model__max_features": [0.5, 0.8, "sqrt"],
            "model__class_weight": [None, "balanced_subsample"]}),
        "Extra Trees": (pipe(ExtraTreesClassifier(n_jobs=t, random_state=SEED)), {
            "model__n_estimators": [250, 450], "model__max_depth": [5, 10, None],
            "model__min_samples_leaf": [5, 15, 30], "model__max_features": [0.5, 0.8, 1.0],
            "model__class_weight": [None, "balanced"]}),
        "Histogram boosting": (pipe(HistGradientBoostingClassifier(early_stopping=False, random_state=SEED)), {
            "model__max_iter": [150, 300], "model__learning_rate": [0.025, 0.05, 0.1],
            "model__max_leaf_nodes": [5, 9, 15], "model__min_samples_leaf": [30, 60, 100],
            "model__l2_regularization": [1, 5, 15]}),
        "XGBoost": (pipe(XGBClassifier(tree_method="hist", n_jobs=t, random_state=SEED, eval_metric="logloss")), {
            "model__n_estimators": [200, 400, 650], "model__learning_rate": [0.025, 0.05, 0.1],
            "model__max_depth": [2, 3, 4], "model__min_child_weight": [5, 15, 30],
            "model__subsample": [0.7, 0.9, 1.0], "model__colsample_bytree": [0.7, 1.0],
            "model__reg_lambda": [3, 10, 30], "model__scale_pos_weight": [1, 3]}),
        "LightGBM": (pipe(LGBMClassifier(n_jobs=t, random_state=SEED, verbosity=-1,
                                         deterministic=True, force_col_wise=True)), {
            "model__n_estimators": [150, 300, 500], "model__learning_rate": [0.025, 0.05, 0.1],
            "model__num_leaves": [5, 9, 15], "model__min_child_samples": [30, 60, 100],
            "model__reg_lambda": [1, 5, 15], "model__colsample_bytree": [0.7, 1.0],
            "model__class_weight": [None, "balanced"]}),
        "CatBoost": (native_cat_pipe(CloneableCatBoostClassifier(
            verbose=False, thread_count=t, random_seed=SEED, allow_writing_files=False,
            loss_function="Logloss")), {
            "model__iterations": [200, 400, 650], "model__depth": [3, 4, 5],
            "model__learning_rate": [0.025, 0.05, 0.1], "model__l2_leaf_reg": [3, 10, 30],
            "model__random_strength": [0.5, 1, 3]}),
    }
    if cfg.profile == "QUICK":
        specs = {k: v for k, v in specs.items() if k in ["Logistic regression", "Histogram boosting", "CatBoost"]}
    return specs


def regressor_specs(cfg: RunConfig) -> dict:
    t = cfg.model_threads
    specs = {
        "Random forest": (pipe(RandomForestRegressor(n_jobs=t, random_state=SEED)), {
            "model__n_estimators": [200, 400], "model__max_depth": [5, 10, None],
            "model__min_samples_leaf": [10, 30, 60], "model__max_features": [0.5, 0.8, 1.0]}),
        "Extra Trees": (pipe(ExtraTreesRegressor(n_jobs=t, random_state=SEED)), {
            "model__n_estimators": [200, 400], "model__max_depth": [6, 12, None],
            "model__min_samples_leaf": [10, 30, 60], "model__max_features": [0.5, 0.8, 1.0]}),
        "Histogram boosting": (pipe(HistGradientBoostingRegressor(early_stopping=False, random_state=SEED)), {
            "model__loss": ["squared_error", "absolute_error"], "model__max_iter": [150, 300],
            "model__learning_rate": [0.025, 0.05, 0.1], "model__max_leaf_nodes": [5, 9, 15],
            "model__min_samples_leaf": [30, 60, 100], "model__l2_regularization": [3, 10, 30]}),
        "XGBoost": (pipe(XGBRegressor(tree_method="hist", n_jobs=t, random_state=SEED)), {
            "model__objective": ["reg:squarederror", "reg:absoluteerror"],
            "model__n_estimators": [200, 400], "model__max_depth": [2, 3, 4],
            "model__learning_rate": [0.025, 0.05, 0.1], "model__min_child_weight": [10, 30, 60],
            "model__reg_lambda": [3, 10, 30], "model__subsample": [0.8, 1.0],
            "model__colsample_bytree": [0.7, 1.0]}),
        "LightGBM": (pipe(LGBMRegressor(n_jobs=t, random_state=SEED, verbosity=-1,
                                        deterministic=True, force_col_wise=True)), {
            "model__objective": ["regression", "regression_l1"],
            "model__n_estimators": [150, 300, 500], "model__learning_rate": [0.025, 0.05, 0.1],
            "model__num_leaves": [5, 9, 15], "model__min_child_samples": [30, 60, 100],
            "model__reg_lambda": [1, 5, 15]}),
        "CatBoost": (native_cat_pipe(CloneableCatBoostRegressor(
            verbose=False, thread_count=t, random_seed=SEED, allow_writing_files=False)), {
            "model__loss_function": ["RMSE", "MAE"], "model__iterations": [200, 400],
            "model__depth": [3, 4, 5], "model__learning_rate": [0.025, 0.05, 0.1],
            "model__l2_leaf_reg": [3, 10, 30]}),
    }
    if cfg.profile == "QUICK":
        specs = {k: v for k, v in specs.items() if k in ["Histogram boosting", "CatBoost"]}
    return specs


def fit_or_resume(cfg: RunConfig, search, features: pd.DataFrame, target: pd.Series, label: str):
    """Fit a RandomizedSearchCV, or reload an identical completed search from disk."""
    digest = hashlib.sha256(b"meps-risk-repo-v1")
    for obj in [features, target]:
        digest.update(pd.util.hash_pandas_object(obj, index=True).to_numpy().tobytes())
    digest.update(repr(features.dtypes.astype(str).to_dict()).encode())
    spec = {"model": repr(search.estimator), "space": repr(search.param_distributions),
            "iterations": search.n_iter, "scoring": repr(search.scoring), "refit": search.refit,
            "seed": search.random_state, "sklearn": sklearn.__version__, "numpy": np.__version__,
            "pandas": pd.__version__, "xgboost": xgboost.__version__,
            "lightgbm": lightgbm.__version__, "catboost": catboost.__version__}
    digest.update(json.dumps(spec, sort_keys=True).encode())
    for tr, va in search.cv:
        digest.update(np.asarray(tr, dtype=np.int64).tobytes())
        digest.update(np.asarray(va, dtype=np.int64).tobytes())
    key = digest.hexdigest()
    safe = "".join(ch if ch.isalnum() else "_" for ch in label)
    checkpoint = cfg.checkpoints / f"{safe}_{key[:20]}.joblib"
    if checkpoint.exists():
        payload = joblib.load(checkpoint)
        if payload["fingerprint"] != key:
            raise RuntimeError("Checkpoint fingerprint mismatch")
        log("RESUMED:", label)
        return payload["search"]
    log("STARTING:", label, "| folds:", len(search.cv), "| candidates:", search.n_iter)
    began = time.time()
    search.fit(features, target)
    tmp = checkpoint.with_suffix(".tmp")
    joblib.dump({"fingerprint": key, "search": search}, tmp)
    tmp.replace(checkpoint)
    log("SAVED:", label, "| seconds:", round(time.time() - began, 1))
    return search
