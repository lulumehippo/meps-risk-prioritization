# Human review of the LLM notes (pilot, about 40 minutes)

The seven automatic checks show that a note agrees with the SHAP facts it was built from. They do
not show that a hospital manager can read it or would use it. This pilot adds people.

## What you need

- `outputs/human_review/llm_note_rating_sheet.xlsx` (30 notes, blind: no automatic results shown)
- `outputs/human_review/llm_note_review_key.csv` (which notes the checks flagged; **do not open until finished**)

Recreate the sheet with `python scripts/make_human_review_sheet.py` (same seed gives the same 30 notes).

## Who is in the sample

30 of the 135 notes the dashboard shows (written by qwen3.5:9b), drawn at random and shown in random
order. All 135 notes passed the seven automatic checks, so all 30 come from passed notes. The review
therefore asks whether passed notes really have no problems and whether a hospital manager would
find them clear and useful. It cannot show how often the checks miss a problem in a failed note.
(If a future run has notes that fail the checks, the script draws up to 10 of them as well, so the
checks themselves can be tested.)

## How to rate each note (about 1 minute)

1. Read the **facts box** (column B). It is exactly what the LLM was given.
2. Read the **note** (column C) and the **review focus** (column D).
3. Answer with the dropdowns:

| Item | Question | Answers |
|---|---|---|
| A1 | Does the risk number equal the facts? | Yes / No |
| A2 | Does every factor the note mentions raise or lower risk as the facts say? | Yes / No |
| A3 | How many of the first three RAISES factors appear in the sentences (plain words count)? | All 3 / 2 of 3 / 1 or 0 |
| A4 | Anything added that is not in the facts (diagnosis, number, history, cause, advice)? | None / Minor / Serious |
| A5 | Causal or certain wording ("causes", "will be hospitalized", "to understand the underlying causes")? | Yes / No |
| B1 | Clear for a non-statistician hospital manager | 1 to 5 |
| B2 | Review focus tells me where to look first | 1 to 5 |
| B3 | Cautious, non-medical tone | 1 to 5 |
| C | Would you show it to a care manager? | Use as is / Use after a small edit / Do not use |

A1 to A5 are checks against the facts box. B1 to B3 and C are your judgment. Rate what is written,
not what the model should have said.

## After rating

1. Read the `Summary` sheet (formulas update by themselves).
2. Run `python scripts/summarize_human_review.py`. It opens the key and writes
   `human_review_summary.csv` and `human_vs_automatic.csv` (where the human and the automatic checks agree,
   and where only one of them flags a note).
3. Report it as a **pilot**: one rater, about 30 notes, not a clinician. A second rater on 10 of the same
   notes would let you report agreement between raters.

## How to read the result

- A high share of A1 and A2 = Yes supports the finding that notes keep the numbers and directions.
- Low A3 or high A5 = the notes need prompt changes or a second retry rule (this is what check 7 targets).
- "Only the human flags" in `human_vs_automatic.csv` = problems the automatic checks miss, which is the
  strongest reason to keep a person in the loop.
- Mean B1 to B3 shows readability and tone, not clinical value. Do not describe the notes as clinically
  useful from this pilot.
