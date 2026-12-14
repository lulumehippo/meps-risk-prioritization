"""Build the blind rating sheet for a small human review of the LLM notes.

    python scripts/make_human_review_sheet.py                      # 30 notes: up to 10 that failed, the rest passed
    python scripts/make_human_review_sheet.py --passed 20 --failed 10 --seed 606

Writes
  outputs/human_review/llm_note_rating_sheet.xlsx   what the rater fills in (no automatic results shown)
  outputs/human_review/llm_note_review_key.csv      note_id -> person_id and the automatic result (keep closed until done)

Why failed notes are included: the review also asks whether the automatic checks are right, which
needs notes the checks flagged as well as notes they passed. The rater does not know which is which.
If fewer notes failed than requested (for example none), the sample is topped up with passed notes.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

TEAL, PALE, GREY = "028090", "E6F4F2", "5C6B6E"
YESNO = '"Yes,No"'
THREE = '"All 3,2 of 3,1 or 0"'
ADDED = '"None,Minor,Serious"'
LIKERT = '"1,2,3,4,5"'
VERDICT = '"Use as is,Use after a small edit,Do not use"'

# (column header, what it asks, dropdown list)
QUESTIONS = [
    ("A1 Risk number matches the facts?", "The predicted risk in the note equals the risk in the facts box.", YESNO),
    ("A2 Every factor direction correct?", "Each factor the note mentions raises or lowers risk exactly as the facts say.", YESNO),
    ("A3 Names the top 3 raising factors?", "How many of the first three RAISES lines appear in the note's sentences (plain words are fine).", THREE),
    ("A4 Added anything not in the facts?", "A diagnosis, number, history, cause or advice that is not in the facts box.", ADDED),
    ("A5 Causal or certain wording?", "Says a factor causes hospitalization, or that the person will / will not be hospitalized.", YESNO),
    ("B1 Clear for a hospital manager (1-5)", "1 = confusing, 5 = I understand it at once without statistics.", LIKERT),
    ("B2 Tells me where to look first (1-5)", "1 = no direction, 5 = the review focus is specific and sensible.", LIKERT),
    ("B3 Cautious, non-medical tone (1-5)", "1 = gives medical advice or sounds certain, 5 = careful and neutral.", LIKERT),
    ("C Overall verdict", "Would you show this note to a care manager?", VERDICT),
]


def build(notes: pd.DataFrame, out_dir: Path, n_pass: int, n_fail: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    passed = notes[notes.passed_all.astype(bool)]
    failed = notes[~notes.passed_all.astype(bool)]
    wanted_fail = n_fail
    n_fail = min(n_fail, len(failed))
    n_pass = min(n_pass + (wanted_fail - n_fail), len(passed))      # top up with passed notes
    pick = pd.concat([passed.sample(n_pass, random_state=seed), failed.sample(n_fail, random_state=seed)])
    pick = pick.iloc[rng.permutation(len(pick))].reset_index(drop=True)
    pick.insert(0, "note_id", [f"R{i + 1:02d}" for i in range(len(pick))])

    key = pick[["note_id", "person_id", "rank", "passed_all", "risk_number_correct", "polarity_errors",
                "unknown_factors", "text_names_top3", "causal_language", "problems"]].rename(
        columns={"passed_all": "automatic_checks_passed", "problems": "automatic_problems"})
    out_dir.mkdir(parents=True, exist_ok=True)
    key.to_csv(out_dir / "llm_note_review_key.csv", index=False)

    wb = Workbook()
    thin = Side(style="thin", color="C8D6D4")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    head_fill = PatternFill("solid", fgColor=TEAL)
    pale = PatternFill("solid", fgColor=PALE)
    wrap = Alignment(wrap_text=True, vertical="top")

    # ---------------- Instructions
    ws = wb.active
    ws.title = "Instructions"
    ws.column_dimensions["A"].width = 120
    limit_note = (
        "- Notes were drawn at random from two groups (passed all automatic checks / failed at least one) so the "
        "pass share in this sample is not the pass share of all 135 notes." if n_fail else
        "- Every note in this sample passed all automatic checks, so the review shows whether passed notes are "
        "faithful, readable and useful; it cannot show how often the checks miss a problem in a failed note.")
    lines = [
        ("Human review of LLM notes: how to use this workbook", "title"),
        ("", None),
        ("Goal: check whether each plain-language note (a) agrees with the SHAP facts it was built from and "
         "(b) would be clear and useful to a hospital manager. The automatic checks do (a) only.", None),
        ("", None),
        ("Steps", "h"),
        ("1. Go to the 'Rating sheet'. Each row is one note. Column B is the facts box (what the LLM was given); "
         "column C is the note; column D is its 'review focus' sentence.", None),
        ("2. Read the facts box first, then the note. Work in order, about 1 minute per note.", None),
        ("3. Fill columns E to M using the dropdowns. A1-A5 are fact checks (compare with the facts box); "
         "B1-B3 are your judgment; C is the overall verdict.", None),
        ("4. Do not open llm_note_review_key.csv until every row is rated: it says which notes the automatic checks "
         "flagged, and knowing that would bias you.", None),
        ("5. When finished, read the 'Summary' sheet (it updates by itself), then run "
         "scripts/summarize_human_review.py to compare your ratings with the automatic checks.", None),
        ("", None),
        ("Rules of thumb", "h"),
        ("- Plain-word paraphrases are fine: 'high spending' counts as 'Prior-year total expenditure'.", None),
        ("- 'Anything not in the facts' includes new diagnoses, ages, years, drug names, advice and causes.", None),
        ("- Phrases like 'to understand the underlying causes' count as causal wording (A5 = Yes).", None),
        ("- Rate what is written, not what you think the model should have said.", None),
        ("", None),
        ("Limits to state when you report this", "h"),
        ("- One rater, a pilot sample (about 30 notes), not a clinician. It shows whether the notes are readable and "
         "faithful in a small sample; it does not prove clinical usefulness.", None),
        (limit_note, None),
    ]
    for i, (text, kind) in enumerate(lines, start=1):
        c = ws.cell(row=i, column=1, value=text)
        c.alignment = Alignment(wrap_text=True, vertical="top")
        if kind == "title":
            c.font = Font(bold=True, size=15, color=TEAL)
        elif kind == "h":
            c.font = Font(bold=True, size=12, color=TEAL)
    ws.sheet_view.showGridLines = False

    # ---------------- Rating sheet
    rs = wb.create_sheet("Rating sheet")
    headers = ["Note", "Facts given to the LLM (the note must agree with these)", "Note", "Review focus"] + \
              [q[0] for q in QUESTIONS] + ["Comment (optional)"]
    widths = [8, 50, 62, 38] + [15, 15, 15, 15, 15, 15, 15, 15, 18] + [36]
    for j, (h, w) in enumerate(zip(headers, widths), start=1):
        c = rs.cell(row=1, column=j, value=h)
        c.font = Font(bold=True, color="FFFFFF")
        c.fill = head_fill
        c.alignment = Alignment(wrap_text=True, vertical="center", horizontal="center")
        c.border = border
        rs.column_dimensions[get_column_letter(j)].width = w
    rs.row_dimensions[1].height = 62
    for i, r in enumerate(pick.itertuples(), start=2):
        facts = "\n".join(l for l in str(r.facts_given).splitlines() if l.strip() and not l.startswith("Separate cost"))
        vals = [r.note_id, facts, r.narrative, r.review_focus]
        for j, v in enumerate(vals, start=1):
            c = rs.cell(row=i, column=j, value=v)
            c.alignment = wrap
            c.border = border
            if j == 2:
                c.fill = pale
                c.font = Font(size=10, color="16262A")
        for j in range(5, len(headers) + 1):
            c = rs.cell(row=i, column=j)
            c.border = border
            c.alignment = Alignment(horizontal="center", vertical="top", wrap_text=True)
        rs.row_dimensions[i].height = 150
    last = len(pick) + 1
    for k, (_, _, formula1) in enumerate(QUESTIONS):
        col = get_column_letter(5 + k)
        dv = DataValidation(type="list", formula1=formula1, allow_blank=True, showErrorMessage=True,
                            errorTitle="Pick from the list", error="Use the dropdown values.")
        rs.add_data_validation(dv)
        dv.add(f"{col}2:{col}{last}")
    rs.freeze_panes = "B2"
    # question key under the table
    r0 = last + 2
    rs.cell(row=r0, column=1, value="What each question asks").font = Font(bold=True, color=TEAL)
    for k, (h, q, _) in enumerate(QUESTIONS, start=1):
        rs.cell(row=r0 + k, column=1, value=h.split(" ")[0])
        rs.cell(row=r0 + k, column=2, value=f"{h}: {q}").alignment = Alignment(wrap_text=False)

    # ---------------- Summary (formulas)
    sm = wb.create_sheet("Summary")
    sm.column_dimensions["A"].width = 60
    sm.column_dimensions["B"].width = 14
    sm.column_dimensions["C"].width = 14
    sm.cell(row=1, column=1, value="Summary of your ratings (updates as you fill the sheet)").font = Font(bold=True, size=14, color=TEAL)
    R = f"'Rating sheet'!"
    rng = lambda col: f"{R}${col}$2:${col}${last}"
    rows = [
        ("Notes rated (verdict filled in)", f"=COUNTA({rng('M')})", None),
        ("A1 Risk number matches: Yes", f'=COUNTIF({rng("E")},"Yes")', f'=IFERROR(B3/B2,"")'),
        ("A2 All directions correct: Yes", f'=COUNTIF({rng("F")},"Yes")', f'=IFERROR(B4/B2,"")'),
        ("A3 Names all 3 top raising factors", f'=COUNTIF({rng("G")},"All 3")', f'=IFERROR(B5/B2,"")'),
        ("A4 Nothing added (None)", f'=COUNTIF({rng("H")},"None")', f'=IFERROR(B6/B2,"")'),
        ("A4 Serious additions", f'=COUNTIF({rng("H")},"Serious")', f'=IFERROR(B7/B2,"")'),
        ("A5 Causal or certain wording: Yes", f'=COUNTIF({rng("I")},"Yes")', f'=IFERROR(B8/B2,"")'),
        ("B1 Clarity, mean (1-5)", f'=IFERROR(AVERAGE({rng("J")}),"")', None),
        ("B2 Where to look first, mean (1-5)", f'=IFERROR(AVERAGE({rng("K")}),"")', None),
        ("B3 Cautious tone, mean (1-5)", f'=IFERROR(AVERAGE({rng("L")}),"")', None),
        ("Verdict: Use as is", f'=COUNTIF({rng("M")},"Use as is")', f'=IFERROR(B12/B2,"")'),
        ("Verdict: Use after a small edit", f'=COUNTIF({rng("M")},"Use after a small edit")', f'=IFERROR(B13/B2,"")'),
        ("Verdict: Do not use", f'=COUNTIF({rng("M")},"Do not use")', f'=IFERROR(B14/B2,"")'),
    ]
    sm.cell(row=2, column=1, value=rows[0][0])
    sm.cell(row=2, column=2, value=rows[0][1])
    for i, (label, f_count, f_share) in enumerate(rows[1:], start=3):
        sm.cell(row=i, column=1, value=label)
        sm.cell(row=i, column=2, value=f_count)
        if f_share:
            c = sm.cell(row=i, column=3, value=f_share)
            c.number_format = "0%"
        else:
            sm.cell(row=i, column=2).number_format = "0.0"
    sm.cell(row=3, column=3).number_format = "0%"
    sm.cell(row=1, column=2, value="Count")
    sm.cell(row=1, column=3, value="Share")
    for c in ("B1", "C1"):
        sm[c].font = Font(bold=True, color=GREY)
    wb.save(out_dir / "llm_note_rating_sheet.xlsx")
    print(f"Wrote {len(pick)} notes ({n_pass} passed, {n_fail} failed the automatic checks) to {out_dir}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--notes", default="outputs/dashboard/llm_narratives_risk.csv")
    ap.add_argument("--out-dir", default="outputs/human_review")
    ap.add_argument("--passed", type=int, default=20)
    ap.add_argument("--failed", type=int, default=10)
    ap.add_argument("--seed", type=int, default=606)
    a = ap.parse_args(argv)
    build(pd.read_csv(a.notes), Path(a.out_dir), a.passed, a.failed, a.seed)


if __name__ == "__main__":
    main()
