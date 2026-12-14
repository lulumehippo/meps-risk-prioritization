"""Streamlit dashboard for the risk prioritization outputs (runs on your own computer).

    streamlit run dashboard/app.py

Reads only the files in outputs/dashboard/ (written by `python run_pipeline.py` and
`python scripts/refresh_review_outputs.py`). Set DASHBOARD_DATA to point elsewhere.
Nothing is uploaded anywhere: Streamlit serves the page on http://localhost:8501.

Written for care-management managers: three tabs, plain wording, no model internals.
The technical tables (model performance, spending models, explanation checks, LLM
comparison) are still produced under outputs/ for the written report.
"""
from __future__ import annotations

import os
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

DATA = Path(os.environ.get("DASHBOARD_DATA", Path(__file__).resolve().parents[1] / "outputs" / "dashboard"))
TEAL, TEAL_DARK, GREY, RED, BLUE = "#028090", "#0B4048", "#B8C4C6", "#D6455D", "#2D7DBB"
st.set_page_config(page_title="Healthcare Risk Prioritization", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 2.2rem; max-width: 1250px;}
div[data-testid="stMetricValue"], div[data-testid="stMetricValue"] * {white-space: normal !important; text-overflow: clip !important; overflow: visible !important; overflow-wrap: anywhere; line-height: 1.15;}
/* Cards are light, so their text colour is set explicitly: otherwise a dark browser/OS theme gives white-on-white. */
div[data-testid="stMetric"] {background: #F4FAF9; border: 1px solid #E3EDEC; border-radius: 10px; padding: 10px 14px;}
div[data-testid="stMetric"] * {color: #0B4048 !important;}
.plain {background:#F4FAF9; color:#16262A; border-left:4px solid #028090; padding:10px 16px; border-radius:6px; margin:6px 0 14px 0;}
.plain * {color:#16262A;}
.plain ul {margin: 4px 0 2px 0; padding-left: 20px;}
</style>""", unsafe_allow_html=True)


@st.cache_data
def _load(name: str, stamp: float) -> pd.DataFrame:
    return pd.read_csv(DATA / name)


def load(name: str) -> pd.DataFrame:
    return _load(name, (DATA / name).stat().st_mtime)


def has(name: str) -> bool:
    return (DATA / name).exists()


def why_not_shown(note) -> str:
    """Say in plain words why a saved note failed the automatic checks."""
    problems = str(note.problems) if isinstance(note.problems, str) else ""
    missing = note.text_missing_factors if isinstance(getattr(note, "text_missing_factors", None), str) else ""
    reasons = []
    names = [x.strip() for x in missing.split(";") if x.strip()]
    if names:
        reasons.append("its text never mentions " + " or ".join(names)
                       + (", which is one of the biggest reasons behind this score" if len(names) == 1
                          else ", which are among the biggest reasons behind this score"))
    if "causal" in problems:
        reasons.append("it uses causal or too-certain wording")
    if "risk must be stated" in problems:
        reasons.append("it does not state the correct risk number")
    if not reasons:
        reasons.append(problems or "one of the checks failed")
    return "; ".join(reasons) + "."


def plain(text: str) -> None:
    st.markdown(f'<div class="plain">{text}</div>', unsafe_allow_html=True)


def show_chart(chart) -> None:
    """Full-width Altair chart; also works on Streamlit versions older than 1.50 (no `width` argument)."""
    try:
        st.altair_chart(chart, width="stretch")
    except TypeError:
        st.altair_chart(chart, use_container_width=True)


def show_table(df, **kwargs) -> None:
    """Full-width table; also works on Streamlit versions older than 1.50 (no `width` argument)."""
    try:
        st.dataframe(df, width="stretch", **kwargs)
    except TypeError:
        st.dataframe(df, use_container_width=True, **kwargs)


def simple_rule_sentence() -> str:
    """One plain sentence on how much better the model is than a simple rule in the 50-person check."""
    if not has("top50_difference_ci_test.csv"):
        return ""
    d = load("top50_difference_ci_test.csv").iloc[0]
    gap, lo, hi = int(d["Observed difference (people)"]), float(d["95% interval low"]), float(d["95% interval high"])
    if lo <= 0 <= hi:
        return (f"A simple rule (age, prior hospital stays, prior spending) does nearly as well. In a 50-person check the "
                f"model found {abs(gap)} {'more' if gap >= 0 else 'fewer'} hospitalized people than the simple rule, but the "
                f"range ({lo:+.0f} to {hi:+.0f}) includes 0, so that difference could be luck.")
    return (f"In a 50-person check the model found {abs(gap)} {'more' if gap >= 0 else 'fewer'} hospitalized people than a "
            f"simple rule (age, prior hospital stays, prior spending); the range is {lo:+.0f} to {hi:+.0f}.")


if not has("persons.csv"):
    st.error(f"No outputs found in {DATA}. Run `python run_pipeline.py` first.")
    st.stop()

persons = load("persons.csv")
test = persons[persons.split == "test"].copy()
n_test, n_cases = len(test), int(test.actual_hospitalized_y2.sum())
notes_final = load("llm_narratives_risk.csv") if has("llm_narratives_risk.csv") else None

# --------------------------------------------------------------------------- header
st.title("Healthcare Risk Prioritization")
st.markdown("**From prediction to action:** who is most likely to be hospitalized next year, why the model "
            "says so, and how many of them a care team would actually find.")
st.warning(
    "**Research prototype, not a clinical tool.** The numbers come from looking back at past national survey data "
    "(MEPS), using adults the model had not seen while it was learning. The factors shown describe how the model "
    "reached a score, not what causes hospitalization. The plain-language notes are checked against those facts, "
    "not yet for clinical usefulness. Small groups give unstable estimates.", icon="⚠️")

t_over, t_rank, t_person = st.tabs(["Overview", "Who to review first", "Why this person"])

# ----------------------------------------------------------------------------- overview
with t_over:
    top5 = int(test.top_5pct.sum())
    c1, c2, c3 = st.columns(3)
    c1.metric("Adults in this check", f"{n_test:,}")
    c2.metric("Hospitalized the next year", f"{n_cases} ({n_cases / n_test:.1%})")
    c3.metric("Highest-risk list (top 5%)", f"{top5:,} adults")
    plain("<b>How to read this dashboard.</b> The model gives every adult a predicted chance of a hospital stay next "
          "year. <i>Who to review first</i> shows how many of the people who were really hospitalized are found when a "
          "team reviews only the top 5%, 10% or 20%. <i>Why this person</i> shows the main factors behind one person's "
          "score, in plain words and in a chart.")
    st.subheader("How predicted risk is spread across adults")
    show_chart(alt.Chart(test).mark_bar(color=TEAL).encode(
        alt.X("predicted_risk:Q", bin=alt.Bin(maxbins=40), axis=alt.Axis(format="%"),
              title="Predicted chance of a hospital stay next year"),
        alt.Y("count()", title="Adults")))
    st.caption("Most adults have a low predicted risk; a small group sits far to the right. "
               f"The average risk is about {load('shap_reasons_risk.csv').base_value.iloc[0]:.1%}."
               if has("shap_reasons_risk.csv") else "Most adults have a low predicted risk.")
    rule = simple_rule_sentence()
    plain("<b>Good to know.</b><ul>"
          "<li>A review list is a way to decide where to look first, not a diagnosis. Most people on a list will not be "
          "hospitalized (see <i>Hospitalized in this list</i> on the next tab).</li>"
          + (f"<li>{rule}</li>" if rule else "")
          + "<li>Predicted spending is a rough guide: spending is very uneven across people, so an individual forecast "
            "can be far off.</li></ul>")

# --------------------------------------------------------------------- who to review first
with t_rank:
    left, right = st.columns([1, 3])
    with left:
        capacity = st.radio("Review capacity", [5, 10, 20], index=0, format_func=lambda v: f"Top {v}% of adults")
        age = st.multiselect("Age group", sorted(test.age_group.unique()))
        sex = st.multiselect("Sex", sorted(test.sex.dropna().unique()))
    view = test[test[f"top_{capacity}pct"]]
    for col, chosen in [("age_group", age), ("sex", sex)]:
        if chosen:
            view = view[view[col].isin(chosen)]
    with right:
        cap = load("capacity_test.csv").set_index("Fraction").loc[capacity / 100]
        a, b, c = st.columns(3)
        a.metric("Adults to review", f"{int(cap.Selected):,}")
        b.metric("Hospitalized people found", f"{int(cap.Cases)} of {n_cases}", f"{cap.Recall:.0%} of all cases")
        c.metric("Hospitalized in this list", f"{cap.Precision:.0%}", f"{cap.Lift:.1f}x the {n_cases / n_test:.0%} overall rate")
        curve = load("capacity_curve_test.csv")
        curve = curve[curve.Fraction <= 0.5].copy()
        curve["Model"] = curve.Model.replace({"Histogram boosting": "Risk model", "Small logistic baseline": "Simple rule"})
        line = alt.Chart(curve).mark_line(strokeWidth=3).encode(
            alt.X("Fraction:Q", axis=alt.Axis(format="%"), title="Share of adults reviewed (highest risk first)"),
            alt.Y("Recall:Q", axis=alt.Axis(format="%"), title="Share of hospitalized people found"),
            color=alt.Color("Model:N", legend=alt.Legend(orient="bottom", title=None),
                            scale=alt.Scale(domain=["Risk model", "Simple rule"], range=[TEAL, GREY])))
        mark = alt.Chart(pd.DataFrame({"Fraction": [capacity / 100]})).mark_rule(strokeDash=[4, 4], color="#6F7F82").encode(x="Fraction:Q")
        show_chart(line + mark)
    plain(f"Reviewing the top {capacity}% means {int(cap.Selected):,} people. In this check, {int(cap.Cases)} of them "
          f"were actually hospitalized the next year, which is {cap.Recall:.0%} of all {n_cases} hospitalized people. "
          "A longer list finds more cases but needs more reviewers.")
    st.subheader(f"Ranked list: top {capacity}% (filters applied: {len(view):,} people)")
    shown = view.sort_values("risk_rank_in_split").copy()
    if notes_final is not None:
        status = notes_final.set_index("person_id").passed_all.map({True: "Available", False: "Summary only"})
        shown["Plain-language note"] = shown.person_id.map(status).fillna("Summary only")
    shown["Hospitalized next year?"] = shown.actual_hospitalized_y2.map({1: "Yes", 0: "No"})
    shown = shown.rename(columns={
        "person_id": "Person", "risk_rank_in_split": "Rank", "predicted_risk": "Predicted risk",
        "age": "Age", "sex": "Sex", "insurance": "Insurance", "prior_hospital_discharges": "Prior-year hospital stays",
        "prior_er_visits": "Prior-year ER visits", "n_chronic_conditions": "Chronic conditions",
        "predicted_cost_rmse_model": "Predicted next-year spending"})
    cols = ["Person", "Rank", "Predicted risk", "Age", "Sex", "Insurance", "Prior-year hospital stays",
            "Prior-year ER visits", "Chronic conditions", "Predicted next-year spending"] + \
           (["Plain-language note"] if "Plain-language note" in shown else []) + ["Hospitalized next year?"]
    shown["Predicted risk"] = shown["Predicted risk"] * 100          # shown as 54.4% with a printf-style format
    show_table(shown[cols], hide_index=True,
               column_config={"Predicted risk": st.column_config.NumberColumn(format="%.1f%%"),
                              "Predicted next-year spending": st.column_config.NumberColumn(format="$%.0f")})
    st.caption("The last column is what actually happened the next year. It is shown only to check the model afterwards; "
               "the model never saw it. Predicted spending is a rough guide.")


# --------------------------------------------------------------------- explanation helpers
def waterfall(rows: pd.DataFrame, base: float, pred: float, keep: int = 10) -> alt.Chart:
    """True waterfall: start at the average risk, add each contribution, finish at the person's risk."""
    rows = rows.sort_values("abs_rank")
    top, rest = rows.head(keep), rows.iloc[keep:]
    items = [(f"{r.display_name} = {r.display_value}", r.shap_percentage_points) for r in top.itertuples()]
    if len(rest):
        items.append((f"{len(rest)} other features combined", float(rest.shap_percentage_points.sum())))
    cum, out = base * 100, []
    for label, v in items:
        start, end = cum, cum + v
        out.append({"label": label, "start": min(start, end), "end": max(start, end), "value": v,
                    "text": f"{v:+.1f} pp", "direction": "Raises risk" if v >= 0 else "Lowers risk"})
        cum = end
    df = pd.DataFrame(out)
    order = list(df.label)
    base_chart = alt.Chart(df)
    bars = base_chart.mark_bar(height=22).encode(
        x=alt.X("start:Q", title="Predicted chance of a hospital stay next year (%)", scale=alt.Scale(zero=False)),
        x2="end:Q", y=alt.Y("label:N", sort=order, title=None, axis=alt.Axis(labelLimit=330, labelOverlap=False, labelFontSize=12)),
        color=alt.Color("direction:N", scale=alt.Scale(domain=["Raises risk", "Lowers risk"], range=[RED, BLUE]),
                        legend=alt.Legend(orient="bottom", title=None)))
    labels = base_chart.mark_text(align="left", dx=6, fontWeight="bold", fontSize=13).encode(
        x="end:Q", y=alt.Y("label:N", sort=order), text="text:N",
        color=alt.Color("direction:N", scale=alt.Scale(domain=["Raises risk", "Lowers risk"], range=[RED, BLUE]), legend=None))
    ref = pd.DataFrame({"x": [base * 100, pred * 100], "what": ["Average", "This person"]})
    rules = alt.Chart(ref).mark_rule(strokeDash=[4, 4], color="#9AA7A9").encode(x="x:Q")
    return (rules + bars + labels).properties(height=max(300, 36 * len(items)))


# -------------------------------------------------------------------------- why this person
with t_person:
    if not has("shap_local_risk.csv"):
        st.info("Explanation files not found. Run the pipeline without --no-shap.")
    else:
        local = load("shap_local_risk.csv")
        reasons = load("shap_reasons_risk.csv").set_index("person_id")
        ordered = test.sort_values("risk_rank_in_split").person_id
        options = ordered[ordered.isin(reasons.index)].tolist()
        pid = st.selectbox("Person (ordered by predicted risk, highest first)", options)
        row = test.set_index("person_id").loc[pid]
        a, b, c = st.columns(3)
        a.metric("Predicted risk", f"{row.predicted_risk:.1%}")
        b.metric("Rank (1 = highest risk)", f"{int(row.risk_rank_in_split)} of {n_test:,}")
        c.metric("Average risk (for comparison)", f"{reasons.loc[pid, 'base_value']:.1%}")
        note = None
        if notes_final is not None:
            notes = notes_final.set_index("person_id")
            if pid in notes.index:
                note = notes.loc[pid]
        st.subheader("Plain-language note")
        if note is not None and bool(note.passed_all):
            label = "Template note (no LLM)" if note.provider == "template" else f"Written by {note.model}"
            st.info(note.narrative)
            st.markdown(f"**Where to look first:** {note.review_focus}")
            st.caption(f"{label}. Checked against the SHAP facts: risk number, factor names and directions, "
                       "the main factors named in the text, and no causal wording.")
        elif note is not None:
            st.warning("The written note is not shown because it did not pass every automatic check: "
                       + why_not_shown(note) + " A short factor summary is shown instead.")
            st.write(reasons.loc[pid, "summary"])
        else:
            st.write(reasons.loc[pid, "summary"])
            n_notes = len(notes_final) if notes_final is not None else 0
            st.caption(f"Plain-language notes were written for the top 5% ({n_notes} people). "
                       "This person has the factor summary only.")
        st.subheader("How the model reached this score")
        rows = local[local.person_id == pid]
        show_chart(waterfall(rows, float(reasons.loc[pid, "base_value"]), float(reasons.loc[pid, "prediction"])))
        plain("Start at the average risk. Each bar adds (red) or removes (blue) percentage points (pp) for one factor, "
              "and the last bar ends at this person's predicted risk. These are patterns the model learned, "
              "<b>not causes</b>.")
        with st.expander("How the plain-language notes are written and checked"):
            n_pass = int(notes_final.passed_all.astype(bool).sum()) if notes_final is not None else 0
            n_all = len(notes_final) if notes_final is not None else 0
            model = notes_final.model.iloc[0] if notes_final is not None and "model" in notes_final else "a local language model"
            st.markdown(
                f"- A language model ({model}) running on this computer turns each person's top factors into a short "
                "note. It is given only the facts shown in the chart (the \"SHAP facts\" in the grey caption above) and "
                "cannot add reasons of its own.\n"
                "- Each note is then checked automatically: the risk number is right, every factor is real and its "
                "direction is right, the biggest raising factors are named in the text, and there is no causal or "
                "too-certain wording.\n"
                "- A note that fails gets one retry; if it still fails, the short factor summary is shown instead.\n"
                + (f"- All {n_pass} of {n_all} notes in this dashboard passed. " if n_all and n_pass == n_all
                   else f"- {n_pass} of {n_all} notes in this dashboard passed. " if n_all else "")
                + "**Passing means a note agrees with the facts, not that it is clinically useful.** That needs people to "
                  "read a sample.")
        with st.expander("Which factors matter most across all adults"):
            top = load("shap_global_risk.csv").sort_values("rank").head(10)
            bars = alt.Chart(top).mark_bar(color=TEAL).encode(
                x=alt.X("share_of_total_abs:Q", axis=alt.Axis(format=".0%"), title="Share of the model's total effect"),
                y=alt.Y("display_name:N", sort=None, title=None, axis=alt.Axis(labelLimit=320, labelFontSize=12)))
            text = alt.Chart(top).mark_text(align="left", dx=4, fontWeight="bold").encode(
                x="share_of_total_abs:Q", y=alt.Y("display_name:N", sort=None),
                text=alt.Text("share_of_total_abs:Q", format=".0%"))
            show_chart((bars + text).properties(height=320))
            st.caption("A longer bar means the factor moves predicted risk more, on average. Whether it raises or "
                       "lowers a particular person's risk is shown in that person's chart above.")
