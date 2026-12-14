"""Rebuild the review-ready outputs from files that already exist. No retraining, no LLM calls.

    python scripts/refresh_review_outputs.py                 # uses ./outputs
    python scripts/refresh_review_outputs.py --out-dir outputs --bootstrap 2000

What it rewrites (about a minute):
  1. top-50 review: top50_review_test.csv, top50_overlap_test.csv, top50_difference_ci_test.csv,
     top_k_sensitivity_test.csv and top50_review_test.png   (needs pooled_outputs/classification_predictions.csv)
  2. the three one-person SHAP waterfall figures
     (needs dashboard/shap_local_*.csv and shap_reasons_*.csv)
  3. LLM notes: re-runs the seven automatic checks on the saved notes, then rewrites the
     comparison tables and the table that explains each check
     (needs dashboard/llm_narratives_*.csv and pooled_outputs/llm_notes_50people_*.csv)

Files are written to outputs/tables, outputs/figures, outputs/dashboard and outputs/pooled_outputs.
If a CSV is open in Excel, close it first or the write fails.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import json  # noqa: E402

from meps_risk.narrate import (check, checks_glossary, facts_from_prompt,  # noqa: E402
                               readable_comparison, summarise, text_gaps)
from meps_risk.review50 import build_review_tables, write_review_outputs  # noqa: E402
from meps_risk.utils import log, save_table  # noqa: E402
from meps_risk.waterfall import plot_person_waterfall  # noqa: E402

WATERFALL_TITLES = {"risk": "Hospitalization risk", "cost_mae": "Expenditure (MAE-selected)",
                    "cost_rmse": "Expenditure (RMSE-selected)"}


def refresh_top50(out: Path, n_boot: int) -> None:
    pred_path = out / "pooled_outputs" / "classification_predictions.csv"
    if not pred_path.exists():
        log(f"SKIP top-50: {pred_path} not found")
        return
    d = pd.read_csv(pred_path)
    tables = build_review_tables(d.Actual_discharge, d.Predicted_risk, d.Small_baseline_risk, d.DUID,
                                 "Histogram boosting", n_boot=n_boot)
    write_review_outputs(tables, out / "tables", out / "figures",
                         extra_dirs=[out / "dashboard", out / "pooled_outputs"])
    shutil.copy(out / "figures" / "top50_review_test.png", out / "pooled_outputs" / "top50_review_test.png")
    f = tables["facts"]
    log(f"top-50: model {f['hits_model']} vs baseline {f['hits_base']} vs random {f['random_expected']:.1f}; "
        f"gap interval {f['gap_low']:+.0f} to {f['gap_high']:+.0f}")


def refresh_waterfalls(out: Path) -> None:
    dash = out / "dashboard"
    for key, title in WATERFALL_TITLES.items():
        local_p, reasons_p = dash / f"shap_local_{key}.csv", dash / f"shap_reasons_{key}.csv"
        if not (local_p.exists() and reasons_p.exists()):
            log(f"SKIP waterfall {key}: SHAP files not found")
            continue
        reasons = pd.read_csv(reasons_p)
        top = reasons.loc[reasons.prediction.idxmax()]
        g = pd.read_csv(local_p)
        g = g[g.person_id == top.person_id]
        info = plot_person_waterfall(g.shap_value.to_numpy(), float(top.base_value), float(top.prediction),
                                     g.display_name.tolist(), g.display_value.astype(str).tolist(), top.units,
                                     f"{title}: highest-prediction person {top.person_id}",
                                     out / "figures" / f"shap_{key}_03_waterfall_top_person.png")
        log(f"waterfall {key}: {top.person_id} (additivity gap {info['additivity_gap']:.1e})")


def rescore(notes: pd.DataFrame) -> pd.DataFrame:
    """Re-run every automatic check on saved notes (no LLM call).

    Check 7 requires the sentences, not only the JSON list, to name the top-3 raising factors. A factor
    name with ' = value' attached counts as a format slip, not as an invented factor.
    """
    notes = notes.copy()
    results = []
    for r in notes.itertuples():
        try:
            listed = json.loads(r.factors_mentioned) if isinstance(r.factors_mentioned, str) else []
        except ValueError:
            listed = []
        note = None
        if isinstance(r.narrative, str) and r.narrative.strip() and bool(r.json_valid):
            note = {"summary": r.narrative, "factors_mentioned": listed,
                    "review_focus": r.review_focus if isinstance(r.review_focus, str) else "",
                    "stated_risk_percent": r.stated_risk_percent}
        facts = facts_from_prompt(r.facts_given)
        res = check(note, facts)
        res["text_missing_factors"] = "; ".join(text_gaps(note, facts["raises"])) if note else ""
        results.append(res)
    out = pd.DataFrame(results, index=notes.index)
    for col in out.columns:
        notes[col] = out[col]
    return notes


def comparison_from(tables: dict[str, pd.DataFrame], active: str | None = None) -> pd.DataFrame:
    rows = [summarise(t) for t in tables.values()]
    comp = pd.DataFrame(rows).sort_values(
        ["passed_all_rate", "notes_with_polarity_error", "first_try_pass_rate", "top3_coverage_rate",
         "median_seconds_per_note"], ascending=[False, True, False, False, True]).reset_index(drop=True)
    comp.insert(0, "rank", np.arange(1, len(comp) + 1))
    comp["used_in_dashboard"] = comp.model.eq(active) if active else comp["rank"].eq(1)
    return comp


def rescore_note_copies(out: Path) -> None:
    """Re-run the checks on every saved copy of the notes so all folders agree.

    The same notes are stored in outputs/dashboard, outputs/pooled_outputs and outputs/llm_runs/<model>/.
    """
    dash_p = out / "dashboard" / "llm_narratives_risk.csv"
    targets = [out / "pooled_outputs" / "llm_narratives_risk.csv", out / "pooled_outputs" / "llm_narratives_all_models.csv",
               *sorted((out / "llm_runs").glob("*/llm_narratives_risk.csv"))]
    for p in targets:
        if not p.exists():
            continue
        t = pd.concat([rescore(g) for _, g in pd.read_csv(p).groupby("model", sort=False)], ignore_index=True)
        order = list(pd.read_csv(dash_p, nrows=0).columns) if dash_p.exists() else []
        t = t[[c for c in order if c in t] + [c for c in t if c not in order]]       # same column order in every copy
        save_table(t, p)
        if p.parent.parent.name == "llm_runs":
            save_table(pd.DataFrame([summarise(t)]), p.parent / "llm_fidelity_summary.csv")
        log(f"rescored {p.relative_to(out)}: passed every check {t.passed_all.mean():.1%} (n={len(t)})")


def refresh_llm(out: Path) -> None:
    tables_dir, dash, pooled = out / "tables", out / "dashboard", out / "pooled_outputs"
    # ---- the notes the dashboard shows (final run)
    final_p = dash / "llm_narratives_risk.csv"
    if final_p.exists():
        final = rescore(pd.read_csv(final_p))
        save_table(final, final_p)
        all_p = dash / "llm_narratives_all_models.csv"
        if all_p.exists():
            allm = pd.read_csv(all_p)
            parts = [final if m == final.model.iloc[0] else rescore(g) for m, g in allm.groupby("model", sort=False)]
            save_table(pd.concat(parts, ignore_index=True), all_p)
        existing = pd.read_csv(dash / "llm_model_comparison.csv") if (dash / "llm_model_comparison.csv").exists() else None
        active = final.model.iloc[0]
        comp = comparison_from({active: final}, active)
        if existing is not None and "median_seconds_per_note" in existing:
            comp["median_seconds_per_note"] = float(existing.median_seconds_per_note.iloc[0])
        for folder in (tables_dir, dash, pooled):
            save_table(comp, folder / "llm_model_comparison.csv")
            save_table(readable_comparison(comp), folder / "llm_model_comparison_readable.csv")
            save_table(comp.drop(columns=["rank", "used_in_dashboard"]), folder / "llm_fidelity_summary.csv")
            save_table(checks_glossary(), folder / "llm_checks_explained.csv")
        save_table(readable_comparison(comp), pooled / "llm_model_comparison_readable.csv")
        save_table(checks_glossary(), pooled / "llm_checks_explained.csv")
        s = comp.iloc[0]
        log(f"final LLM notes ({s.model}, {int(s.narratives)} people): passed every check "
            f"{s.passed_all_rate:.1%} (check 7 alone {s.text_names_top3_rate:.1%})")
    else:
        log(f"SKIP final LLM notes: {final_p} not found")
    rescore_note_copies(out)
    # ---- the 50-person comparison of three local models
    files = sorted(pooled.glob("llm_notes_50people_*.csv"))
    active = locals().get("active")
    if files:
        scored = {}
        for p in files:
            t = rescore(pd.read_csv(p))
            dash_p = dash / "llm_narratives_risk.csv"
            order = list(pd.read_csv(dash_p, nrows=0).columns) if dash_p.exists() else []
            t = t[[c for c in order if c in t] + [c for c in t if c not in order]]
            save_table(t, p)                                  # whole file (the llama file holds all 135)
            scored[t.model.iloc[0]] = t[t["rank"] <= 50]     # the comparison uses the top-50 people only
        old50 = tables_dir / "llm_model_comparison_50people.csv"
        raw_secs = {}
        for cand in (old50, pooled / "llm_model_comparison_50people.csv"):
            if cand.exists():
                o = pd.read_csv(cand)
                if "median_seconds_per_note" in o and "model" in o:
                    raw_secs = dict(zip(o.model, o.median_seconds_per_note))
                elif "Median seconds per note" in o and "LLM" in o:
                    raw_secs = dict(zip(o.LLM, o["Median seconds per note"]))
                break
        comp50 = comparison_from(scored, active)
        for m, sec in raw_secs.items():
            if sec and not pd.isna(sec):
                comp50.loc[comp50.model == m, "median_seconds_per_note"] = float(sec)
        readable = readable_comparison(comp50)
        for folder in (tables_dir, pooled, dash):
            save_table(readable, folder / "llm_model_comparison_50people.csv")
        for r in comp50.itertuples():
            log(f"50-person comparison: {r.model}: passed every check {r.passed_all_rate:.0%}")
    else:
        log("SKIP 50-person comparison: no llm_notes_50people_*.csv files")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default="outputs")
    ap.add_argument("--bootstrap", type=int, default=2000, help="household-bootstrap resamples for the top-50 gap")
    ap.add_argument("--only", nargs="+", choices=["top50", "waterfall", "llm"], default=["top50", "waterfall", "llm"])
    a = ap.parse_args(argv)
    out = Path(a.out_dir)
    if "top50" in a.only:
        refresh_top50(out, a.bootstrap)
    if "waterfall" in a.only:
        refresh_waterfalls(out)
    if "llm" in a.only:
        refresh_llm(out)
    log("Done. Rerun `streamlit run dashboard/app.py` to see the updated tables.")


if __name__ == "__main__":
    main()
