"""SHAP explanations for the frozen hospitalization and expenditure models.

Method (chosen for exactness and speed so EVERY test-set person can be explained):
  * sklearn / XGBoost / LightGBM trees: shap.TreeExplainer on the preprocessed
    matrix. The classifier is explained on the probability scale with
    interventional perturbation over a training-only background. One-hot and
    missing-indicator columns are summed back to the 30 original features.
  * CatBoost: CatBoost's own exact SHAP values (raw output; dollars for cost).
  * Anything else (ensemble or calibrated risk rule): model-agnostic
    PermutationExplainer on the 30 original features.
Fidelity checks saved to outputs/tables/shap_fidelity.csv:
  1. additivity: base + sum(contributions) reproduces each prediction;
  2. background stability (tree interventional only): rerun with a different
     training background and compare feature rankings;
  3. agreement with a model-agnostic PermutationExplainer on a sample.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import shap
from catboost import CatBoostClassifier, CatBoostRegressor
from scipy.stats import spearmanr
from sklearn.ensemble import (ExtraTreesClassifier, ExtraTreesRegressor,
                              HistGradientBoostingClassifier, HistGradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from lightgbm import LGBMClassifier, LGBMRegressor
from xgboost import XGBClassifier, XGBRegressor

from .config import CAT_FEATURES, FEATURE_TITLES, FEATURES, NUMERIC, SEED, RunConfig
from .data import label_lookup
from .waterfall import plot_person_waterfall
from .utils import log, save_fig, save_table

TREE_TYPES = (HistGradientBoostingClassifier, HistGradientBoostingRegressor,
              RandomForestClassifier, RandomForestRegressor, ExtraTreesClassifier,
              ExtraTreesRegressor, XGBClassifier, XGBRegressor, LGBMClassifier, LGBMRegressor)
FOREST_TYPES = (RandomForestClassifier, RandomForestRegressor, ExtraTreesClassifier, ExtraTreesRegressor)
CATBOOST_TYPES = (CatBoostClassifier, CatBoostRegressor)


def person_ids(index) -> np.ndarray:
    return np.array([f"P{int(i) + 1:05d}" for i in index])


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def _owner_of(output_name: str) -> str:
    rest = output_name.split("__", 1)[-1]
    rest = rest.removeprefix("missingindicator_")
    if rest in FEATURES:
        return rest
    candidates = [f for f in FEATURES if rest.startswith(f + "_")]
    if not candidates:
        raise KeyError(f"Cannot map transformed column {output_name!r} to a feature")
    return max(candidates, key=len)


def _group(values: np.ndarray, owners: list) -> np.ndarray:
    out = np.zeros((values.shape[0], len(FEATURES)))
    pos = {f: j for j, f in enumerate(FEATURES)}
    for k, owner in enumerate(owners):
        out[:, pos[owner]] += values[:, k]
    return out


def _class1(values, expected):
    values = np.asarray(values)
    expected = np.ravel(np.asarray(expected, dtype=float))
    if values.ndim == 3:
        values = values[:, :, 1] if values.shape[2] > 1 else values[:, :, 0]
    return values, float(expected[1] if expected.size > 1 else expected[0])


def _hgb_untie(model, A: np.ndarray) -> np.ndarray:
    """SHAP's tree engine compares in float32, sklearn's HistGradientBoosting in float64.

    HGB thresholds can equal observed values (quantile bins), so a value equal to a
    threshold after float32 rounding may be routed differently. Move such values
    one float32 step to the side sklearn routes them; predictions are unchanged
    (checked by the caller) and the tree engine now follows the same path.
    """
    if not hasattr(model, "_predictors"):
        return A
    thresholds: dict = {}
    for iteration in model._predictors:
        for tree in iteration:
            nodes = tree.nodes
            inner = ~nodes["is_leaf"].astype(bool)
            for f, t in zip(nodes["feature_idx"][inner], nodes["num_threshold"][inner]):
                thresholds.setdefault(int(f), set()).add(float(t))
    A = A.copy()
    for f, ts in thresholds.items():
        ts = np.array(sorted(ts))
        ts32 = ts.astype(np.float32)
        col = A[:, f]
        col32 = col.astype(np.float32)
        for t64, t32 in zip(ts, ts32):
            hit = col32 == t32
            if not hit.any():
                continue
            left = hit & (col <= t64)
            right = hit & (col > t64)
            col[left] = np.nextafter(t32, np.float32(-np.inf)).astype(np.float64)
            col[right] = np.nextafter(t32, np.float32(np.inf)).astype(np.float64)
        A[:, f] = col
    return A


def tree_shap(pipeline, X_explain, X_background, classifier: bool):
    """Exact SHAP for a fitted Pipeline(prep, tree model). Returns values (n, 30), base, units."""
    prep, model = pipeline.named_steps["prep"], pipeline.named_steps["model"]
    if isinstance(model, CATBOOST_TYPES):
        from catboost import Pool
        Xt = pd.DataFrame(prep.transform(X_explain), columns=NUMERIC + CAT_FEATURES)
        for c in NUMERIC:
            Xt[c] = Xt[c].astype(float)
        pool = Pool(Xt, cat_features=list(range(len(NUMERIC), len(NUMERIC) + len(CAT_FEATURES))))
        sv = model.get_feature_importance(pool, type="ShapValues")
        values = pd.DataFrame(sv[:, :-1], columns=NUMERIC + CAT_FEATURES)[FEATURES].to_numpy()
        base = np.asarray(sv[:, -1], dtype=float)
        return values, base, ("log-odds" if classifier else "dollars"), "CatBoost native SHAP"
    if not isinstance(model, TREE_TYPES):
        raise TypeError(f"No tree explainer for {type(model).__name__}")
    owners = [_owner_of(n) for n in prep.get_feature_names_out()]
    Xe = np.asarray(prep.transform(X_explain), dtype=float)
    Xb = np.asarray(prep.transform(X_background), dtype=float)
    if isinstance(model, (HistGradientBoostingClassifier, HistGradientBoostingRegressor)):
        out = (lambda A: model.predict_proba(A)[:, 1]) if classifier else model.predict
        Xe2, Xb2 = _hgb_untie(model, Xe), _hgb_untie(model, Xb)
        if np.array_equal(out(Xe2), out(Xe)) and np.array_equal(out(Xb2), out(Xb)):
            Xe, Xb = Xe2, Xb2
    if classifier:
        masker = shap.maskers.Independent(Xb, max_samples=len(Xb))
        explainer = shap.TreeExplainer(model, data=masker, model_output="probability",
                                       feature_perturbation="interventional")
        method = "TreeExplainer interventional (probability)"
    elif isinstance(model, FOREST_TYPES):
        explainer = shap.TreeExplainer(model)       # path-dependent, exact, fast for forests
        method = "TreeExplainer path-dependent"
    else:
        explainer = shap.TreeExplainer(model, data=shap.maskers.Independent(Xb, max_samples=len(Xb)),
                                       feature_perturbation="interventional")
        method = "TreeExplainer interventional (raw)"
    values, base = _class1(explainer.shap_values(Xe, check_additivity=False), explainer.expected_value)
    return _group(values, owners), np.full(len(Xe), base), ("probability" if classifier else "dollars"), method


class _Codec:
    """Reversible numeric coding of string categories for the permutation masker."""

    def __init__(self, *frames):
        joined = pd.concat(frames)
        self.levels = {c: pd.Index(pd.unique(joined[c])) for c in CAT_FEATURES}

    def encode(self, frame):
        out = frame[FEATURES].copy()
        for c in CAT_FEATURES:
            out[c] = self.levels[c].get_indexer(frame[c]).astype(float)
        return out.to_numpy(dtype=float)

    def decode(self, values):
        frame = pd.DataFrame(np.asarray(values, dtype=float), columns=FEATURES)
        for c in CAT_FEATURES:
            frame[c] = self.levels[c].to_numpy()[np.rint(frame[c].to_numpy()).astype(int)]
        return frame


def permutation_shap(predict_fn, X_explain, X_background, n_permutations=5, seed=SEED):
    codec = _Codec(X_background, X_explain)
    B, E = codec.encode(X_background), codec.encode(X_explain)
    explainer = shap.PermutationExplainer(lambda a: np.asarray(predict_fn(codec.decode(a)), dtype=float),
                                          shap.maskers.Independent(B, max_samples=len(B)), seed=seed)
    res = explainer(E, max_evals=(2 * E.shape[1] + 1) * n_permutations, batch_size=256, silent=True)
    return np.asarray(res.values, dtype=float), np.asarray(res.base_values, dtype=float).reshape(-1)


def display_frame(X_rows: pd.DataFrame, labels: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Original-unit numeric values (for plots) and readable strings (for text/dashboard)."""
    numeric = pd.DataFrame(index=X_rows.index, columns=FEATURES, dtype=float)
    text = pd.DataFrame(index=X_rows.index, columns=FEATURES, dtype=object)
    for c in FEATURES:
        if c in NUMERIC:
            v = pd.to_numeric(X_rows[c])
            v = np.expm1(v) if c.startswith("Log_") else v
            numeric[c] = v
            if c == "Log_TOTEXPY1":
                text[c] = v.map(lambda x: "missing" if pd.isna(x) else f"${x:,.0f}")
            else:
                text[c] = v.map(lambda x: "missing" if pd.isna(x) else f"{x:,.0f}")
        else:
            mapping = labels.get(c, {})
            text[c] = X_rows[c].astype(str).map(lambda s: mapping.get(s, s))
    return numeric, text


# ----------------------------------------------------------------------------
# Main entry
# ----------------------------------------------------------------------------
def _endpoint_outputs(cfg, key, title, values, base, prediction, units, rows_X, labels, method):
    ids = person_ids(rows_X.index)
    numeric, text = display_frame(rows_X, labels)
    names = [FEATURE_TITLES[c] for c in FEATURES]

    def contribution(v: float) -> str:
        if units == "probability":
            return f"{v * 100:+.1f} pp"
        if units == "dollars":
            return ("+" if v >= 0 else "-") + f"${abs(v):,.0f}"
        return f"{v:+.3f}"

    wide = pd.DataFrame(values, columns=FEATURES)
    wide.insert(0, "person_id", ids)
    wide["base_value"], wide["prediction"] = base, prediction
    save_table(wide, cfg.out_dir / "explanations" / key / "shap_values_wide.csv")

    global_table = pd.DataFrame({"feature": FEATURES, "display_name": names,
                                 "mean_abs_shap": np.abs(values).mean(0),
                                 "mean_signed_shap": values.mean(0),
                                 "share_of_total_abs": np.abs(values).mean(0) / np.abs(values).mean(0).sum(),
                                 "units": units, "method": method})
    global_table = global_table.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    global_table.insert(0, "rank", np.arange(1, len(global_table) + 1))
    save_table(global_table, cfg.dashboard / f"shap_global_{key}.csv")

    order = np.argsort(-np.abs(values), axis=1)
    rank = np.empty_like(order)
    rank[np.arange(len(order))[:, None], order] = np.arange(1, len(FEATURES) + 1)
    long = pd.DataFrame({
        "person_id": np.repeat(ids, len(FEATURES)),
        "feature": np.tile(FEATURES, len(ids)), "display_name": np.tile(names, len(ids)),
        "display_value": text.to_numpy().reshape(-1),
        "shap_value": values.reshape(-1),
        "abs_rank": rank.reshape(-1), "units": units})
    if units == "probability":
        long["shap_percentage_points"] = long.shap_value * 100
    save_table(long, cfg.dashboard / f"shap_local_{key}.csv")

    reasons = []
    for i, pid in enumerate(ids):
        up = [j for j in np.argsort(-values[i]) if values[i, j] > 0][:3]
        down = [j for j in np.argsort(values[i]) if values[i, j] < 0][:2]
        def describe(j):
            return f"{names[j]} = {text.iat[i, j]} ({contribution(values[i, j])})"
        row = {"person_id": pid, "prediction": prediction[i], "base_value": base[i], "units": units}
        for k in range(3):
            row[f"raises_{k + 1}"] = describe(up[k]) if k < len(up) else ""
        for k in range(2):
            row[f"lowers_{k + 1}"] = describe(down[k]) if k < len(down) else ""
        row["summary"] = ("Raised by: " + "; ".join(describe(j) for j in up) if up else "Nothing raised it") + \
                         (". Lowered by: " + "; ".join(describe(j) for j in down) if down else "") + "."
        reasons.append(row)
    save_table(pd.DataFrame(reasons), cfg.dashboard / f"shap_reasons_{key}.csv")

    # Figures (categorical features have no numeric value, hence NaN warnings are expected)
    import warnings
    import matplotlib.pyplot as plt
    warnings.filterwarnings("ignore", message="All-NaN slice encountered")
    unit_label = {"probability": "probability", "dollars": "dollars", "log-odds": "log-odds"}[units]
    num_display = numeric.copy()
    expl = shap.Explanation(values=values, base_values=base, data=num_display.to_numpy(dtype=float),
                            feature_names=names)
    shap.plots.bar(expl, max_display=15, show=False)
    plt.gca().set_title(f"{title}: global importance ({cfg.shap_explain_split} set)")
    plt.gca().set_xlabel(f"Mean |SHAP| ({unit_label})")
    save_fig(plt.gcf(), cfg.figures / f"shap_{key}_01_global_bar.png")
    shap.plots.beeswarm(expl, max_display=15, show=False, plot_size=(11, 7))
    plt.gca().set_title(f"{title}: direction of contributions (categorical features in grey)")
    save_fig(plt.gcf(), cfg.figures / f"shap_{key}_02_beeswarm.png")
    # One-person waterfall: custom drawing so every value label sits in the same place (right of its bar).
    top = int(np.argmax(prediction))
    plot_person_waterfall(values[top], float(np.ravel(base)[top]), float(prediction[top]), names,
                          text.iloc[top].tolist(), units,
                          f"{title}: highest-prediction person {ids[top]}",
                          cfg.figures / f"shap_{key}_03_waterfall_top_person.png")
    return global_table


def _repair_rows(values, base, target, predict_fn, X_rows, background, tol):
    """Re-explain any row whose contributions do not add up, with PermutationExplainer."""
    err = np.abs(base + values.sum(1) - target)
    bad = np.flatnonzero(err > tol)
    if len(bad):
        log(f"  {len(bad)} row(s) failed tree additivity; re-explaining them with PermutationExplainer.")
        pv, pb = permutation_shap(predict_fn, X_rows.iloc[bad], background.iloc[:100], n_permutations=10)
        values, base = values.copy(), base.copy()
        values[bad], base[bad] = pv, pb
    return values, base, len(bad)


def run_explanations(cfg: RunConfig, cohort: dict, splits: dict, state: dict) -> pd.DataFrame:
    X = cohort["X"]
    labels = label_lookup(cohort["category_labels"])
    tr = splits["indices"]["train"]
    rows = np.arange(len(X)) if cfg.shap_explain_split == "all" else splits["indices"][cfg.shap_explain_split]
    X_rows = X.iloc[rows]
    background = X.iloc[tr].sample(min(cfg.shap_background_rows, len(tr)), random_state=SEED)
    fidelity = []

    def additivity(endpoint, values, base, target, tol, repaired):
        err = float(np.abs(base + values.sum(1) - target).max())
        fidelity.append({"endpoint": endpoint, "check": "additivity_max_abs_error", "value": err,
                         "threshold": tol, "pass": bool(err <= tol)})
        fidelity.append({"endpoint": endpoint, "check": "rows_repaired_with_permutation",
                         "value": repaired, "threshold": None, "pass": True})

    # ----------------------------------------------------- hospitalization risk
    predictor = state["risk_predictor"]
    risk = predictor.predict(X_rows)
    single = len(predictor.members) == 1 and predictor.calibrator is None
    model = next(iter(predictor.members.values()))
    tree_ok = single and not isinstance(model.named_steps["model"], CATBOOST_TYPES) \
        and isinstance(model.named_steps["model"], TREE_TYPES)
    if tree_ok:
        values, base, units, method = tree_shap(model, X_rows, background, classifier=True)
        values, base, repaired = _repair_rows(values, base, risk, predictor.predict, X_rows, background, 1e-6)
    else:
        log("Risk rule is not a single sklearn/XGBoost/LightGBM tree model: using PermutationExplainer (slower).")
        values, base = permutation_shap(predictor.predict, X_rows, background.iloc[:100], n_permutations=5)
        units, method, repaired = "probability", "PermutationExplainer", 0
    log("Risk SHAP:", method, "| rows explained:", len(rows))
    additivity("risk", values, base, risk, 1e-6, repaired)

    if tree_ok:
        bg2 = X.iloc[tr].sample(min(cfg.shap_background_rows, len(tr)), random_state=SEED + 11)
        sub = X_rows.iloc[:min(300, len(X_rows))]
        v2, *_ = tree_shap(model, sub, bg2, classifier=True)
        rho = spearmanr(np.abs(values[:len(sub)]).mean(0), np.abs(v2).mean(0)).statistic
        per_row = np.median([np.corrcoef(values[i], v2[i])[0, 1] for i in range(len(sub))])
        fidelity += [{"endpoint": "risk", "check": "background_stability_rank_spearman",
                      "value": float(rho), "threshold": 0.9, "pass": bool(rho > 0.9)},
                     {"endpoint": "risk", "check": "background_stability_median_row_corr",
                      "value": float(per_row), "threshold": 0.9, "pass": bool(per_row > 0.9)}]
        if cfg.fidelity_rows > 0:
            n = min(cfg.fidelity_rows, len(X_rows))
            sub, bg_small = X_rows.iloc[:n], background.iloc[:50]
            tv, *_ = tree_shap(model, sub, bg_small, classifier=True)
            pv, _ = permutation_shap(predictor.predict, sub, bg_small, n_permutations=10)
            rho = spearmanr(np.abs(tv).mean(0), np.abs(pv).mean(0)).statistic
            per_row = np.median([np.corrcoef(tv[i], pv[i])[0, 1] for i in range(n)])
            fidelity += [{"endpoint": "risk", "check": "permutation_agreement_rank_spearman",
                          "value": float(rho), "threshold": 0.8, "pass": bool(rho > 0.8)},
                         {"endpoint": "risk", "check": "permutation_agreement_median_row_corr",
                          "value": float(per_row), "threshold": 0.8, "pass": bool(per_row > 0.8)}]
    _endpoint_outputs(cfg, "risk", "Hospitalization risk", values, base, risk, units, X_rows, labels, method)

    # ------------------------------------- expenditure (one per selected role)
    for role, name in state["cost_roles"].items():
        key = "cost_" + role.split("-")[0].lower()
        model = state["cost_models"][name]
        raw = np.asarray(model.predict(X_rows), dtype=float)
        tol = 0.01  # dollars
        inner = model.named_steps["model"]
        if isinstance(inner, CATBOOST_TYPES + TREE_TYPES):
            values, base, units, method = tree_shap(model, X_rows, background, classifier=False)
            values, base, repaired = _repair_rows(values, base, raw, model.predict, X_rows, background, tol)
        else:
            values, base = permutation_shap(model.predict, X_rows, background.iloc[:100], n_permutations=5)
            units, method, repaired = "dollars", "PermutationExplainer", 0
        additivity(key, values, base, raw, tol, repaired)
        fidelity.append({"endpoint": key, "check": "rows_with_negative_raw_prediction_clipped_to_0",
                         "value": int((raw < 0).sum()), "threshold": None, "pass": True})
        log(f"Cost SHAP ({role}: {name}):", method)
        _endpoint_outputs(cfg, key, f"Expenditure ({role})", values, base, np.maximum(raw, 0),
                          units, X_rows, labels, method)

    fidelity = pd.DataFrame(fidelity)
    save_table(fidelity, cfg.tables / "shap_fidelity.csv")
    log("SHAP fidelity checks:\n" + fidelity.to_string(index=False))
    return fidelity
