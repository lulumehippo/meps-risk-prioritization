"""Collect everything the Streamlit dashboard needs into outputs/dashboard/."""
from __future__ import annotations

import platform
import shutil
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from .config import DIAGNOSES, FEATURE_TITLES, PANELS, RunConfig
from .data import clean_nonnegative, label_lookup
from .explain import person_ids
from .utils import log, save_table, write_json

# table in outputs/tables -> short description (also copied into outputs/dashboard)
DASHBOARD_TABLES = {
    "cohort_flow.csv": "Eligibility flow per panel (original -> final adults)",
    "split_summary.csv": "Train/validation/test sizes, households and case rates",
    "feature_dictionary.csv": "The 30 predictors: MEPS source, labels, treatment",
    "category_value_labels.csv": "Official MEPS labels for every category code",
    "classification_tuning_summary.csv": "Training-CV results per model family",
    "classification_validation.csv": "Validation comparison used to select the classifier",
    "classification_test.csv": "Held-out test metrics: selected model and baselines",
    "classification_bootstrap_CI.csv": "Household-bootstrap 95% intervals (test)",
    "classification_sensitivity.csv": "Weighted (LONGWT) and ALL5RDS sensitivity metrics",
    "confusion_matrix.csv": "Test confusion matrix at the locked threshold",
    "capacity_test.csv": "Top 5/10/20% review-capacity results (test)",
    "capacity_curve_test.csv": "Capacity curve 1%..100% for model and baseline (test)",
    "roc_curve_test.csv": "ROC curve points (test)",
    "pr_curve_test.csv": "Precision-recall curve points (test)",
    "calibration_curve_test.csv": "Calibration curve, 8 quantile bins (test)",
    "validation_thresholds.csv": "Threshold grid on validation (used to lock 0.09)",
    "threshold_curve_test_descriptive.csv": "Same grid on test; descriptive only, never for selection",
    "subgroup_test.csv": "Subgroup metrics (sex, race/ethnicity, panel, age group)",
    "regression_validation.csv": "Validation comparison of cost models and baselines",
    "regression_test.csv": "Held-out cost metrics for both selected models and baselines",
    "regression_weighted_test.csv": "LONGWT-weighted cost metrics",
    "regression_bootstrap_CI.csv": "Household-bootstrap 95% intervals for cost metrics",
    "cost_decile_calibration_test.csv": "Mean predicted vs actual cost by predicted decile",
    "spending_concentration_test.csv": "Share of actual spending captured by top-ranked adults",
    "shap_fidelity.csv": "SHAP additivity, stability and permutation-agreement checks",
    "top50_review_test.csv": "Top-50 review list: model vs simple baseline vs random picks (test)",
    "top50_overlap_test.csv": "Top-50 lists: who is on both lists, only the model's, only the baseline's",
    "top50_difference_ci_test.csv": "Top-50: model-minus-baseline gap with household-bootstrap 95% interval",
    "top_k_sensitivity_test.csv": "Same comparison for list sizes 25, 50, 100, 135 (top 5%) and 270 (top 10%)",
    "llm_checks_explained.csv": "Plain-language definition of every automatic check on the LLM notes",
    "llm_fidelity_summary.csv": "LLM narrative checks: JSON, risk number, polarity, coverage",
    "llm_model_comparison.csv": "Every LLM that ran, ranked by fidelity, with speed",
    "llm_model_comparison_readable.csv": "Same comparison with plain-language column names",
}
LABELLED = [("SEX", "sex"), ("REGIONY1", "region"), ("INSURCY1", "insurance"),
            ("POVCATY1", "income_vs_poverty"), ("MARRYY1X", "marital_status"),
            ("RTHLTH2", "perceived_health"), ("MNHLTH2", "perceived_mental_health"),
            ("ADLHLP1", "adl_help"), ("IADLHP1", "iadl_help")]
PRIOR = [("IPDISY1", "prior_hospital_discharges"), ("ERTOTY1", "prior_er_visits"),
         ("RXTOTY1", "prior_prescriptions"), ("OBTOTVY1", "prior_office_visits"),
         ("OPTOTVY1", "prior_outpatient_visits"), ("DVTOTY1", "prior_dental_visits"),
         ("TOTEXPY1", "prior_total_expenditure")]


def _within_split_rank(df: pd.DataFrame, column: str) -> tuple[np.ndarray, np.ndarray]:
    rank = np.zeros(len(df), dtype=int)
    pct = np.zeros(len(df))
    for _, idx in df.groupby("split").indices.items():
        order = np.argsort(-df[column].to_numpy()[idx], kind="stable")
        r = np.empty(len(idx), dtype=int)
        r[order] = np.arange(1, len(idx) + 1)
        rank[idx] = r
        pct[idx] = 100 * (1 - (r - 1) / len(idx))
    return rank, pct


def build_person_table(cfg: RunConfig, cohort: dict, splits: dict, state: dict) -> pd.DataFrame:
    pooled, X, y, cost = cohort["pooled"], cohort["X"], cohort["y"], cohort["cost"]
    labels = label_lookup(cohort["category_labels"])
    n = len(X)
    df = pd.DataFrame({"person_id": person_ids(range(n)), "split": splits["labels"]})
    df["in_sample"] = df.split.eq("train")
    df["source_panel"] = pooled.SOURCE_PANEL.to_numpy()
    df["panel_years"] = df.source_panel.map({p: s["years"] for p, s in PANELS.items()})
    df["age"] = pooled.AGEY1X.to_numpy()
    df["age_group"] = pd.cut(df.age, [17, 34, 49, 64, 120], labels=["18-34", "35-49", "50-64", "65+"]).astype(str)
    for col, name in LABELLED:
        df[name] = X[col].map(lambda s, c=col: labels.get(c, {}).get(s, s)).to_numpy()
    race = pd.to_numeric(pooled.RACETHX, errors="coerce").astype("Int64").astype(str)
    df["race_ethnicity_audit_only"] = race.map(lambda s: labels.get("RACETHX", {}).get(s, s)).to_numpy()
    for col, name in PRIOR:
        df[name] = clean_nonnegative(pooled[col]).to_numpy()
    flags = pd.DataFrame({FEATURE_TITLES[d]: X[d].eq("yes") for d in DIAGNOSES})
    df["n_chronic_conditions"] = flags.sum(1).to_numpy()
    df["chronic_conditions"] = flags.apply(lambda r: "; ".join(r.index[r.to_numpy()]), axis=1).to_numpy()

    df["predicted_risk"] = state["risk_all"]
    df["baseline_risk"] = state["baseline_all"]
    df["risk_rank_in_split"], df["risk_percentile_in_split"] = _within_split_rank(df, "predicted_risk")
    sizes = df.groupby("split").person_id.transform("size")
    for f in [5, 10, 20]:
        df[f"top_{f}pct"] = df.risk_rank_in_split <= np.ceil(sizes * f / 100)
    df["risk_band"] = np.select([df.top_5pct, df.top_10pct, df.top_20pct],
                                ["Top 5%", "Top 5-10%", "Top 10-20%"], "Below top 20%")
    df["flagged_at_threshold"] = df.predicted_risk >= state["threshold"]
    for role, values in state["cost_all"].items():
        df["predicted_cost_" + role.split("-")[0].lower() + "_model"] = values
    df["cost_rank_in_split"], _ = _within_split_rank(df, "predicted_cost_rmse_model")

    df["actual_hospitalized_y2"] = y.to_numpy()
    df["actual_discharges_y2"] = pooled.IPDISY2.to_numpy()
    df["actual_expenditure_y2"] = cost.to_numpy()
    df["longwt"] = pooled.LONGWT.to_numpy()
    df["all5rds"] = pooled.ALL5RDS.to_numpy()
    save_table(pd.DataFrame({"person_id": df.person_id, "DUPERSID": pooled.DUPERSID.astype(str),
                             "DUID": pooled.DUID.astype(str)}), cfg.private / "person_id_map.csv")
    return df


def export_dashboard(cfg: RunConfig, cohort: dict, splits: dict, state: dict,
                     verification: pd.DataFrame | None = None) -> None:
    persons = build_person_table(cfg, cohort, splits, state)
    persons.to_csv(cfg.dashboard / "persons.csv", index=False)
    try:
        persons.to_parquet(cfg.dashboard / "persons.parquet", index=False)
    except Exception as exc:  # pyarrow missing is not fatal
        log("Parquet export skipped:", exc)

    labels = label_lookup(cohort["category_labels"])
    copied = {}
    for name, description in DASHBOARD_TABLES.items():
        src = cfg.tables / name
        if not src.exists():
            continue
        if name == "subgroup_test.csv":
            sub = pd.read_csv(src)
            def nice(row):
                if row.Field in ("SEX", "RACETHX"):
                    return labels.get(row.Field, {}).get(str(row.Group), str(row.Group))
                if row.Field == "SOURCE_PANEL":
                    return f"Panel {row.Group}"
                return str(row.Group)
            sub["Group_label"] = sub.apply(nice, axis=1)
            sub.to_csv(cfg.dashboard / name, index=False)
        else:
            shutil.copy(src, cfg.dashboard / name)
        copied[name] = description

    inventory = []
    for path in sorted(cfg.dashboard.glob("*.csv")):
        frame = pd.read_csv(path, nrows=0)
        rows = sum(1 for _ in path.open()) - 1
        inventory.append({"file": path.name, "rows": rows, "columns": len(frame.columns),
                          "description": copied.get(path.name, _describe(path.name))})
    save_table(pd.DataFrame(inventory), cfg.dashboard / "_inventory.csv")

    import sklearn, shap, catboost, lightgbm, xgboost
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": cfg.to_dict(), "locked_choices": state["locked"],
        "cost_roles": state["cost_roles"], "cost_fresh_selection": state.get("cost_fresh_selection"),
        "threshold": state["threshold"], "data_sha256": cohort["data_sha256"],
        "versions": {"python": platform.python_version(), "pandas": pd.__version__,
                     "numpy": np.__version__, "scikit-learn": sklearn.__version__,
                     "shap": shap.__version__, "catboost": catboost.__version__,
                     "lightgbm": lightgbm.__version__, "xgboost": xgboost.__version__},
        "verification": None if verification is None else verification.to_dict("records"),
        "notes": ["Rows with split == 'train' carry in-sample predictions; use test rows for evaluation views.",
                  "Observed year-2 outcomes are retrospective evaluation data, not inputs to the model.",
                  "race_ethnicity_audit_only is for subgroup auditing; it is not a model input.",
                  "SHAP values describe the model's predictions, not causal effects."],
        "files": inventory,
    }
    write_json(cfg.dashboard / "run_manifest.json", manifest)
    log("Dashboard files written to", cfg.dashboard.resolve())


def _describe(name: str) -> str:
    if name == "persons.csv":
        return "One row per eligible adult: attributes, risk/cost predictions, ranks, outcomes"
    if name.startswith("shap_global_"):
        return "Global SHAP importance for " + name[len("shap_global_"):-4]
    if name.startswith("shap_local_"):
        return "Per-person, per-feature SHAP contributions (long) for " + name[len("shap_local_"):-4]
    if name == "llm_narratives_all_models.csv":
        return "LLM notes from every model that ran (column 'model')"
    if name == "llm_narratives_risk.csv":
        return "Plain-language LLM note per prioritized person, with fidelity checks"
    if name.startswith("shap_reasons_"):
        return "Top raising/lowering factors per person, as text (LLM input) for " + name[len("shap_reasons_"):-4]
    return ""
