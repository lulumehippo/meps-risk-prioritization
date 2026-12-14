"""Summarize the filled-in rating sheet and compare it with the automatic checks.

    python scripts/summarize_human_review.py
    python scripts/summarize_human_review.py --sheet outputs/human_review/llm_note_rating_sheet.xlsx

Run it only after every row is rated (it opens the key that shows which notes the automatic checks
flagged). Writes outputs/human_review/human_review_summary.csv and human_vs_automatic.csv.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

COLS = {5: "A1_risk_number", 6: "A2_directions", 7: "A3_top3_named", 8: "A4_added", 9: "A5_causal",
        10: "B1_clarity", 11: "B2_where_to_look", 12: "B3_tone", 13: "C_verdict", 14: "comment"}


def load(sheet: Path) -> pd.DataFrame:
    raw = pd.read_excel(sheet, sheet_name="Rating sheet", header=0, keep_default_na=False, na_values=[""])   # "None" is an answer
    df = pd.DataFrame({"note_id": raw.iloc[:, 0]})
    for idx, name in COLS.items():
        df[name] = raw.iloc[:, idx - 1]
    return df[df.note_id.astype(str).str.fullmatch(r"R\d+")].reset_index(drop=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sheet", default="outputs/human_review/llm_note_rating_sheet.xlsx")
    ap.add_argument("--key", default="outputs/human_review/llm_note_review_key.csv")
    ap.add_argument("--out-dir", default="outputs/human_review")
    a = ap.parse_args(argv)
    ratings = load(Path(a.sheet))
    key = pd.read_csv(a.key)
    done = ratings.dropna(subset=["C_verdict"])
    if len(done) < len(ratings):
        print(f"WARNING: only {len(done)} of {len(ratings)} notes have a verdict; rate all rows first.")
    n = len(done)
    d = done.merge(key, on="note_id")

    rows = [("Notes rated", n, "")]
    def share(label, mask):
        rows.append((label, int(mask.sum()), f"{100 * mask.mean():.0f}%"))
    share("A1 risk number matches the facts", d.A1_risk_number.eq("Yes"))
    share("A2 every factor direction correct", d.A2_directions.eq("Yes"))
    share("A3 names all 3 top raising factors", d.A3_top3_named.eq("All 3"))
    share("A4 nothing added beyond the facts", d.A4_added.eq("None"))
    share("A4 serious additions", d.A4_added.eq("Serious"))
    share("A5 causal or certain wording", d.A5_causal.eq("Yes"))
    for c, label in [("B1_clarity", "B1 clarity"), ("B2_where_to_look", "B2 tells where to look"),
                     ("B3_tone", "B3 cautious tone")]:
        rows.append((f"{label}, mean of 1-5", round(float(pd.to_numeric(d[c]).mean()), 2), ""))
    for v in ["Use as is", "Use after a small edit", "Do not use"]:
        share(f"Verdict: {v}", d.C_verdict.eq(v))
    out = Path(a.out_dir)
    pd.DataFrame(rows, columns=["Measure", "Count / value", "Share of rated notes"]).to_csv(
        out / "human_review_summary.csv", index=False)

    human_ok = (d.A1_risk_number.eq("Yes") & d.A2_directions.eq("Yes") & d.A3_top3_named.eq("All 3")
                & d.A4_added.eq("None") & d.A5_causal.eq("No"))
    # (label, human says there is a problem, automatic check says there is a problem)
    pairs = [("Overall: any fact problem (A1-A5) vs any automatic check failed", ~human_ok,
              ~d.automatic_checks_passed.astype(bool)),
             ("Risk number (A1) vs automatic risk-number check", ~d.A1_risk_number.eq("Yes"),
              ~d.risk_number_correct.astype(bool)),
             ("Directions (A2) vs automatic polarity check", ~d.A2_directions.eq("Yes"),
              d.polarity_errors.fillna(0).gt(0)),
             ("Top-3 named in text (A3) vs automatic text check 7", ~d.A3_top3_named.eq("All 3"),
              ~d.text_names_top3.astype(bool)),
             ("Causal wording (A5) vs automatic causal-language check", d.A5_causal.eq("Yes"),
              d.causal_language.fillna(False).astype(bool))]
    table = []
    for label, human, auto in pairs:
        table.append({"Comparison": label, "Notes": n,
                      "Both flag a problem": int((human & auto).sum()),
                      "Neither flags a problem": int((~human & ~auto).sum()),
                      "Only the human flags": int((human & ~auto).sum()),
                      "Only the automatic check flags": int((~human & auto).sum()),
                      "Agreement": f"{100 * (human == auto).mean():.0f}%"})
    pd.DataFrame(table).to_csv(out / "human_vs_automatic.csv", index=False)
    print(pd.DataFrame(rows, columns=["Measure", "Count / value", "Share"]).to_string(index=False))
    print()
    print(pd.DataFrame(table).to_string(index=False))
    print(f"\nWrote {out / 'human_review_summary.csv'} and {out / 'human_vs_automatic.csv'}")


if __name__ == "__main__":
    main()
