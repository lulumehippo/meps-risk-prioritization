"""Write outputs/pooled_outputs/ with the same file names and columns as the Colab notebook.

The dashboard team built against the notebook's `pooled_outputs` folder, so this
folder reproduces it exactly (plus a `person_id` column on the prediction files,
which joins to persons.csv and the SHAP/LLM files). SHAP, LLM and person-level
dashboard files are copied in as well, so one folder can be handed over.
"""
from __future__ import annotations

import shutil

import numpy as np
import pandas as pd

from .config import RunConfig
from .explain import person_ids
from .utils import log, save_table

# Files the notebook wrote to pooled_outputs that this pipeline writes to outputs/tables
SAME_AS_NOTEBOOK = [
    "classification_test.csv", "confusion_matrix.csv", "capacity_test.csv",
    "classification_sensitivity.csv", "classification_bootstrap_CI.csv",
    "regression_weighted_test.csv", "regression_bootstrap_CI.csv",
    "classification_tuning_summary.csv", "classification_validation.csv",
    "calibration_validation.csv", "validation_thresholds.csv", "regression_validation.csv",
    "subgroup_test.csv", "cohort_flow.csv", "split_summary.csv", "feature_dictionary.csv",
]
# Extra dashboard files copied alongside (SHAP, LLM notes, curves, person table)
DASHBOARD_EXTRAS = [
    "persons.csv", "capacity_curve_test.csv", "roc_curve_test.csv", "pr_curve_test.csv",
    "calibration_curve_test.csv", "cost_decile_calibration_test.csv", "spending_concentration_test.csv",
    "top50_review_test.csv", "top50_overlap_test.csv", "top50_difference_ci_test.csv",
    "top_k_sensitivity_test.csv", "llm_checks_explained.csv", "llm_model_comparison_readable.csv",
    "shap_fidelity.csv", "llm_narratives_risk.csv",
    "llm_narratives_all_models.csv", "llm_model_comparison.csv", "llm_fidelity_summary.csv",
    "run_manifest.json",
]
DASHBOARD_PREFIXES = ("shap_global_", "shap_local_", "shap_reasons_")


def export_pooled_outputs(cfg: RunConfig, cohort: dict, splits: dict, state: dict) -> None:
    out = cfg.out_dir / "pooled_outputs"
    out.mkdir(parents=True, exist_ok=True)
    pooled, y, cost = cohort["pooled"], cohort["y"], cohort["cost"]
    te = splits["indices"]["test"]
    meta = pooled.iloc[te].reset_index(drop=True)

    # classification_predictions.csv (notebook columns, then person_id)
    cls = meta[["DUPERSID", "DUID", "SOURCE_PANEL", "LONGWT"]].copy()
    cls["Actual_discharge"] = y.iloc[te].to_numpy()
    cls["Predicted_risk"] = state["risk_all"][te]
    cls["Small_baseline_risk"] = state["baseline_all"][te]
    cls["person_id"] = person_ids(te)
    save_table(cls, out / "classification_predictions.csv")

    # heldout_predictions.csv
    held = meta[["DUPERSID", "DUID", "SOURCE_PANEL", "LONGWT"]].copy()
    held["Actual_discharge"] = y.iloc[te].to_numpy()
    held["Predicted_risk"] = state["risk_all"][te]
    held["Actual_cost"] = cost.iloc[te].to_numpy()
    held["MAE_model_cost"] = state["cost_all"]["MAE-selected"][te]
    held["RMSE_model_cost"] = state["cost_all"]["RMSE-selected"][te]
    held["person_id"] = person_ids(te)
    save_table(held, out / "heldout_predictions.csv")

    # regression_test.csv without the extra Role column (notebook format)
    reg = cfg.tables / "regression_test.csv"
    if reg.exists():
        save_table(pd.read_csv(reg).drop(columns=["Role"], errors="ignore"), out / "regression_test.csv")

    copied = 0
    for name in SAME_AS_NOTEBOOK:
        if (cfg.tables / name).exists():
            shutil.copy(cfg.tables / name, out / name)
            copied += 1
    extras = [cfg.dashboard / n for n in DASHBOARD_EXTRAS if (cfg.dashboard / n).exists()]
    extras += [p for p in cfg.dashboard.glob("*.csv") if p.name.startswith(DASHBOARD_PREFIXES)]
    for path in extras:
        shutil.copy(path, out / path.name)

    checks = {"rows": len(held), "cases": int(held.Actual_discharge.sum()),
              "risk_in_0_1": bool(held.Predicted_risk.between(0, 1).all()),
              "costs_nonnegative": bool((held[["MAE_model_cost", "RMSE_model_cost"]] >= 0).all().all()),
              "ids_unique": bool(held.DUPERSID.is_unique)}
    if not all(v for k, v in checks.items() if isinstance(v, bool)):
        raise RuntimeError(f"pooled_outputs sanity check failed: {checks}")
    log(f"pooled_outputs written: {out.resolve()} ({2 + 1 + copied + len(extras)} files; "
        f"{checks['rows']} test adults, {checks['cases']} hospitalized)")
