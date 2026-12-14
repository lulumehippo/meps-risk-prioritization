"""Run the full study: data -> splits -> models -> SHAP -> LLM narratives -> dashboard files."""
from __future__ import annotations

import joblib
import pandas as pd

from .classification import run_classification
from .config import RunConfig
from .dashboard_export import export_dashboard
from .pooled_export import export_pooled_outputs
from .data import load_cohort
from .expenditure import run_expenditure
from .explain import run_explanations
from .narrate import run_narratives
from .plots import classification_figures, expenditure_figures
from .splits import make_splits
from .utils import log, write_json
from .verify import verify_against_report

STAGES = ("train", "explain", "narrate", "dashboard")


def run(cfg: RunConfig, stages=STAGES, rebuild_cohort: bool = False) -> dict:
    cfg.apply_profile()
    cfg.make_dirs()
    log("Profile:", cfg.profile, "| locked choices:", cfg.use_locked_choices, "| stages:", ", ".join(stages))
    cohort = load_cohort(cfg, use_cache=not rebuild_cohort)
    splits = make_splits(cfg, cohort)
    X, y, cost = cohort["X"], cohort["y"], cohort["cost"]
    te = splits["indices"]["test"]
    state_path = cfg.models / "final_models.joblib"

    if "train" in stages:
        cls = run_classification(cfg, cohort, splits)
        cls["X_test"] = X.iloc[te]
        classification_figures(cfg, cls, y.iloc[te].to_numpy())
        exp = run_expenditure(cfg, cohort, splits, cls["clusters"])
        expenditure_figures(cfg, exp, cost.iloc[te])
        verification = verify_against_report(cfg, cls, exp)
        state = {"risk_predictor": cls["predictor"], "small_baseline": cls["small_baseline"],
                 "locked": cls["locked"], "threshold": cls["threshold"],
                 "risk_all": cls["risk_all"], "baseline_all": cls["baseline_all"],
                 "cost_models": exp["models"], "cost_roles": exp["roles"],
                 "cost_fresh_selection": exp["fresh_selection"], "cost_all": exp["cost_all"],
                 "verification": verification, "profile": cfg.profile}
        joblib.dump(state, state_path)
        write_json(cfg.tables / "locked_choices.json",
                   {**cls["locked"], "cost_roles": exp["roles"],
                    "cost_fresh_selection": exp["fresh_selection"]})
        log("Saved frozen models to", state_path)
    else:
        if not state_path.exists():
            raise FileNotFoundError(f"{state_path} not found: run the 'train' stage first.")
        state = joblib.load(state_path)
        log("Loaded frozen models from", state_path)

    if "explain" in stages:
        if cfg.run_shap:
            run_explanations(cfg, cohort, splits, state)
        else:
            log("SHAP skipped (--no-shap).")
    if "narrate" in stages:
        if cfg.run_shap or (cfg.dashboard / "shap_local_risk.csv").exists():
            run_narratives(cfg, splits, state)
        else:
            log("Narratives skipped: they need SHAP outputs.")
    if "dashboard" in stages:
        export_dashboard(cfg, cohort, splits, state, state.get("verification"))
        export_pooled_outputs(cfg, cohort, splits, state)
    log("Done.")
    return state
