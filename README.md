# From Prediction to Action: Explainable AI for Healthcare Risk Prioritization

DATA 606 Capstone (UMBC, M.P.S. Data Science), Team 1: Sudeep Jones Remulla (statistics),
Keerthana Kanike (coding), Luke Lu (visualization and presentation).

Care-management teams can review only a small share of their patients. Using year-1
demographics, health history and service use from the Medical Expenditure Panel Survey (MEPS),
this project predicts next-year hospitalization and healthcare expenditure for adults, ranks
people for limited care-management capacity, explains each prediction with SHAP, and turns those
explanations into checked plain-language notes written by a local LLM. It is a retrospective
research prototype, not a clinical tool.

**Contents:**
[Project at a glance](#project-at-a-glance) |
[Quick start](#quick-start) |
[The dashboard](#the-dashboard) |
[Data](#data) |
[Repository layout](#repository-layout) |
[Running the full pipeline](#running-the-full-pipeline) |
[LLM notes](#llm-notes-with-local-models-recommended) |
[Reproducing the reported numbers](#reproducing-the-reported-numbers) |
[Outputs](#outputs) |
[Method summary](#method-summary) |
[Limitations](#limitations) |
[License and data terms](#license-and-data-terms)

## Project at a glance

**Question.** If a care-management team can review only the top 5%, 10% or 20% of adults, how
many of the people who really are hospitalized the next year does a risk model find, and can the
reasons behind each score be explained to non-technical staff in a trustworthy way?

**Audience.** Hospital managers and care-management managers.

**Results on the held-out test set** (2,694 adults, 239 hospitalized the next year = 8.9%; the
test set was used once, after all choices were locked on the validation set):

| Question | Result |
|---|---|
| How well does the model rank people? | AUROC 0.787 (95% CI 0.757 to 0.814) vs 0.745 for a simple 3-variable baseline (gain +0.042, CI +0.022 to +0.064) |
| What if only the top 5% / 10% / 20% can be reviewed? | 135 / 270 / 539 people hold 50 / 86 / 130 of the 239 hospitalized people (precision 37% / 32% / 24%, which is 4.2x / 3.6x / 2.7x the 8.9% base rate) |
| Is it clearly better than the simple rule? | Not proven. Average precision 0.276 vs 0.253 (gain +0.023, CI -0.011 to +0.062); in a 50-person review the model found 24 hospitalized people and the simple rule 20 (gap +4, CI -4 to +11). Both intervals include 0 |
| Which factors matter most overall? | Prior-year spending (13.6% of total SHAP importance), age (13.4%) and prior-year emergency visits (10.5%) |
| Do the plain-language notes agree with the SHAP facts? | All 135 dashboard notes (written by qwen3.5:9b) pass all 7 automatic checks. On the 50 highest-risk people: qwen3.5:9b 50 of 50, llama3.1:8b 35 of 50, gemma3:12b 21 of 50 |

<p>
<img src="outputs/figures/01_classification_evaluation.png" width="49%" alt="Held-out precision-recall, ROC, calibration and cumulative case capture">
<img src="outputs/figures/shap_risk_01_global_bar.png" width="40%" alt="Global SHAP importance for the hospitalization model">
</p>

**Key features**

- **Risk ranking** from 30 year-1 predictors, with seven model families compared on a
  household-grouped validation split and one final test.
- **Capacity view** that shows how many hospitalized people a team finds when it reviews only
  the top 5%, 10% or 20%, next to a simple rule and random selection.
- **Per-person explanations** with SHAP, shown as a waterfall chart of the factors behind a score.
- **Plain-language notes** written by a local LLM from the SHAP facts only, with seven automatic
  checks, one corrective retry and a fallback summary.
- **Honest uncertainty:** household-bootstrap intervals, a simple baseline and a random baseline
  next to every headline number.
- **A local dashboard** for non-technical care managers (three tabs, no code).

**What to keep in mind.** This is a retrospective look at survey data, not a clinical tool. SHAP
describes the model, not causes of hospitalization. The automatic checks show that a note agrees
with its SHAP facts, not that care managers find it useful. Estimates for small subgroups are
unstable. See [Limitations](#limitations).

## Quick start

The repository already contains the results of the full run (`outputs/dashboard/`), so the
dashboard opens without downloading MEPS data or retraining anything (a few minutes, mostly package installation).

1. **Get the code.** On GitHub choose **Code > Download ZIP** and unzip it, or run `git clone`
   with this repository's URL.
2. **Open a terminal in the repository folder** and create a virtual environment (Python 3.11 to
   3.13; `python3` on macOS/Linux if `python` is not found):

   ```bash
   python -m venv .venv
   ```

3. **Activate it and install the packages:**

   ```bash
   # Windows (PowerShell): .venv\Scripts\Activate.ps1
   # Windows (cmd):        .venv\Scripts\activate.bat
   # macOS / Linux:        source .venv/bin/activate
   pip install -r requirements.txt
   ```

   If PowerShell refuses to run `Activate.ps1`, run
   `Set-ExecutionPolicy -Scope Process Bypass` once in that window and try again.

4. **Start the dashboard** with the Python of the virtual environment:

   ```bash
   python -m streamlit run dashboard/app.py
   ```

5. **Open http://localhost:8501** if the browser does not open by itself. Press `Ctrl+C` in the
   terminal to stop it.

The dashboard runs only on your computer and reads the CSV files in `outputs/dashboard/`; it
sends nothing anywhere. Always start it from the virtual environment, so that it uses the package
versions in `requirements.txt` rather than another Python installation on the machine.

To reproduce the analysis from the raw MEPS files, see
[Running the full pipeline](#running-the-full-pipeline).

## The dashboard

The dashboard has three tabs for care managers. The person shown below is a pseudonymous
`person_id`, not a real identifier.

**1. Overview.** How many adults were checked, how many were hospitalized the next year, how
predicted risk is spread, and what a review list can and cannot tell you.

![Overview tab](docs/images/dashboard_overview.png)

**2. Who to review first.** Choose a review capacity (top 5%, 10% or 20%) and optionally filter
by age group and sex. The tab shows how many hospitalized people the list finds, compared with
a simple rule.

![Who to review first tab](docs/images/dashboard_who_to_review_first.png)

**3. Why this person.** Pick a person to see the predicted risk, rank, a plain-language note
(written by qwen3.5:9b and checked against the SHAP facts) and a waterfall chart of the factors
behind the score. Factors describe the model, not causes.

![Why this person tab](docs/images/dashboard_why_this_person.png)

## Data

| File | Panel | Years | Records | Eligible adults |
|---|---|---|---|---|
| [HC-252](https://meps.ahrq.gov/mepsweb/data_stats/download_data_files_detail.jsp?cboPufNumber=HC-252) | 27 | 2022-2023 | 8,292 | 6,513 |
| [HC-257](https://meps.ahrq.gov/mepsweb/data_stats/download_data_files_detail.jsp?cboPufNumber=HC-257) | 28 | 2023-2024 | 8,872 | 7,079 |

The pipeline downloads both Stata files into `data/raw/` on the first run. If the download is
blocked, download `h252dta.zip` and `h257dta.zip` from the links above and place them in `data/raw/`.

Eligible adults: age 18+ at the end of year 1, observed in both years (`YEARIND = 1`), valid
year-2 outcomes and a positive longitudinal weight. Panels are stacked, not merged.

## Repository layout

```
├── run_pipeline.py            # entry point
├── requirements.txt
├── src/meps_risk/
│   ├── config.py              # features, seeds, search budgets, locked choices, reported results
│   ├── data.py                # download, cleaning, 30-feature cohort, MEPS value labels
│   ├── splits.py              # household-grouped train/validation/test and CV folds
│   ├── models.py              # model families, pipelines, checkpointed search
│   ├── metrics.py             # AP, AUROC, Brier, capacity, ECE, regression metrics
│   ├── classification.py      # hospitalization: tune, select, lock, test, bootstrap
│   ├── expenditure.py         # expenditure: tune, select by MAE and RMSE, test
│   ├── explain.py             # SHAP for every test person + fidelity checks
│   ├── narrate.py             # LLM notes from SHAP + fidelity checks (7 automatic checks)
│   ├── review50.py            # top-50 review tables, bootstrap interval and figure
│   ├── waterfall.py           # one-person SHAP waterfall chart
│   ├── plots.py               # evaluation figures
│   ├── dashboard_export.py    # tidy files for the dashboard
│   ├── verify.py              # compares rerun numbers with the report
│   └── pipeline.py            # runs the stages in order
├── dashboard/app.py           # Streamlit dashboard (runs locally)
├── scripts/
│   ├── refresh_review_outputs.py   # rebuild top-50 tables, waterfalls, LLM tables without retraining
│   ├── make_human_review_sheet.py  # blind rating sheet for a sample of LLM notes
│   └── summarize_human_review.py   # summarize the completed rating sheet
├── docs/
│   ├── human_review_guide.md  # how to rate a sample of LLM notes (rating sheet in outputs/human_review/)
│   └── images/                # dashboard screenshots used in this README
├── notebooks/                 # 01_eda.ipynb (EDA), colab_run.ipynb (full run in Colab)
├── tests/                     # synthetic data generator and smoke test
├── .streamlit/config.toml     # dashboard theme
├── data/raw/                  # MEPS files (not committed)
├── data/splits/               # saved split assignments (committed)
├── outputs/                   # tables, figures, dashboard files (committed, except private/)
└── LICENSE
    ├── pooled_outputs/              # same files and columns as the Colab notebook's folder
    ├── human_review/                # rating sheet for a sample of LLM notes (not yet filled in)
    └── llm_runs/<provider-model>/   # notes and checks for each LLM that ran
```

Local LLM weights are stored by Ollama or LM Studio in their own folders, never inside the
repository, and the LLM response cache lives in `artifacts/` (not committed).

## Setup in VS Code

This is the same environment as in [Quick start](#quick-start), with VS Code configured for it.

1. Install Python 3.11 to 3.13 and open the repository folder in VS Code.
   **macOS only:** LightGBM and XGBoost need OpenMP. Install it once with
   `brew install libomp` (get Homebrew from https://brew.sh if `brew` is not found).
2. In the terminal:
   ```bash
   python -m venv .venv
   # Windows: .venv\Scripts\activate     macOS/Linux: source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. `Ctrl+Shift+P` > "Python: Select Interpreter" > choose `.venv`.

## Running in Google Colab

`notebooks/colab_run.ipynb` runs the whole project in Colab, including the LLM step with free
open models (Ollama on Colab's free T4 GPU):

1. Set `GITHUB_URL` in the notebook's first code cell to this repository's URL, or upload
   `meps-risk-prioritization.zip` to the top of your Google Drive.
2. Open `notebooks/colab_run.ipynb` in Colab (File > Upload notebook, or from Drive).
3. Runtime > Change runtime type > T4 GPU, then Runtime > Run all.

The project folder lives in Drive, so outputs, trained models and LLM notes survive a
disconnect; rerunning the cells resumes where it stopped. The notebook downloads
`pooled_outputs.zip` at the end.

## Running the full pipeline

`run_pipeline.py` runs four stages in order:

| Stage | What it does | Main outputs |
|---|---|---|
| `train` | Load MEPS, build cohort, split, tune 7 classifiers and 6 regressors, lock choices, test once, bootstrap, verify against the report | `outputs/tables/`, `outputs/figures/`, `artifacts/models/` |
| `explain` | SHAP for every test person (risk and both cost models) with fidelity checks | `shap_*` files |
| `narrate` | One or more LLMs rewrite each prioritized person's SHAP factors as a short note; every note is checked and the models are compared | `llm_narratives_risk.csv`, `llm_model_comparison.csv`, `outputs/llm_runs/` |
| `dashboard` | Gathers everything into `outputs/dashboard/` | `persons.csv`, `run_manifest.json`, `_inventory.csv` |

```bash
python run_pipeline.py                                    # all four stages
python run_pipeline.py --stages explain narrate dashboard # reuse saved models
python run_pipeline.py --stages narrate dashboard         # redo only the LLM notes
python tests/smoke_test.py                                # 3-5 minute check on fake data
python scripts/refresh_review_outputs.py                  # rebuild review tables/figures from saved outputs (about 1 minute)
python -m streamlit run dashboard/app.py                  # open the dashboard (local only)
```

These commands are also in the VS Code Run and Debug menu (`.vscode/launch.json`).

The dashboard has three tabs for care managers: Overview, Who to review first, and Why this person.
The technical tables (model performance, spending models, explanation checks, model comparison)
are not shown there; they are in `outputs/tables/` and `outputs/dashboard/`.

The full run takes roughly 30 to 60 minutes on a laptop CPU, mostly the CatBoost and forest
searches. Each finished model search is checkpointed in `artifacts/checkpoints/`, so an
interrupted run resumes where it stopped.

### LLM notes with local models (recommended)

Local models are free, have no rate limits, and keep all data on your computer.
[Ollama](https://ollama.com) is the simplest way to run them on Windows, macOS or Linux and uses
an NVIDIA/AMD GPU or Apple silicon automatically.

**1. Install Ollama and download models (once)**

```bash
# Windows / macOS: install from https://ollama.com/download (it then runs in the background)
# Linux:           curl -fsSL https://ollama.com/install.sh | sh
ollama pull qwen3.5:9b
ollama pull gemma3:12b
ollama pull llama3.1:8b
ollama list                       # shows what is downloaded
```

**2. Pick models that fit your machine**

| Your machine | Good choices (Ollama tag, download size) |
|---|---|
| 8 GB RAM, no GPU | `qwen3.5:4b`, `gemma3:4b`, `qwen3:4b` (about 3 GB each) |
| 16 GB RAM, or GPU with 8-12 GB | `qwen3.5:9b` (6.6 GB), `gemma3:12b` (8.1 GB), `llama3.1:8b`, `qwen3:8b` |
| 32 GB RAM / Apple 32 GB, or GPU with 16-24 GB | `gpt-oss:20b` (14 GB), `mistral-small3.2:24b` (15 GB), `gemma3:27b` (17 GB), `qwen3.5:27b` (17 GB), `gemma4:26b` (18 GB) |
| 64 GB+ or two 24 GB GPUs | `llama3.3:70b` (43 GB) |

Bigger models make fewer fidelity errors. Models of about 4B parameters work because the
request forces the JSON format, but expect more corrective retries.

**3. Test the setup with one fake person (seconds)**

```bash
python run_pipeline.py --llm-check --llm-provider ollama --llm-models qwen3.5:9b,gemma3:12b,llama3.1:8b
```

This confirms the server is running, the models are downloaded (it prints the `ollama pull`
command if not), and prints each model's answer, time and check result.

**4. Compare models, then run the best one on the full review list**

```bash
# compare three families on the 50 highest-risk test people (needs saved models from 'train')
python run_pipeline.py --stages narrate dashboard --llm-provider ollama \
    --llm-models qwen3.5:9b,gemma3:12b,llama3.1:8b --llm-people 50

# the full top-5% review list (135 people, the default) with the best model of the comparison
# (qwen3.5:9b in the reported run); the first 50 come from the cache
python run_pipeline.py --stages narrate dashboard --llm-provider ollama --llm-model qwen3.5:9b
```

Every model gets its own folder `outputs/llm_runs/<provider-model>/`. The ranking is saved to
`outputs/tables/llm_model_comparison.csv` (numbers) and `llm_model_comparison_readable.csv` (the
same table with plain column names such as "Passed all 7 checks: 135 of 135 (100%)"; each check
is defined in `llm_checks_explained.csv`). The best model's notes go to
`outputs/dashboard/llm_narratives_risk.csv`.
Use `--llm-active <model>` to choose a different one. The dashboard shows the notes of the active
model only; the model comparison tables stay in `outputs/tables/`.

Speed depends on hardware: roughly 1 to 5 seconds per note on a GPU and 10 to 60 seconds on a
CPU for 8-12B models. `--llm-check` prints the time, so you can estimate before a long run.

To run everything in one command, add the LLM options to the full run:

```bash
python run_pipeline.py --llm-provider ollama --llm-models qwen3.5:9b,gemma3:12b,llama3.1:8b
```

With the default `--llm-provider auto` and no API key set, a running Ollama server is detected
automatically. If nothing is available, template notes (no LLM) are written with a warning, so
the dashboard always has something to show.

**Other local servers.** Anything with an OpenAI-compatible endpoint works:

| Tool | Start it | Then run with |
|---|---|---|
| [LM Studio](https://lmstudio.ai) (desktop app) | Download a model, open the Developer tab, Start Server | `--llm-provider lmstudio --llm-model <name shown in LM Studio>` |
| llama.cpp | `llama-server -m model.gguf --port 8080` | `--llm-provider llamacpp` |
| vLLM (Linux + NVIDIA) | `vllm serve <hf-model-id>` | `--llm-provider vllm --llm-model <hf-model-id>` |

Use `--llm-base-url` if a server runs on another port or computer (for example a lab GPU
machine). Useful environment variables: `LLM_TIMEOUT` (seconds per request, default 600; raise
it for large models on CPU) and `OLLAMA_MODELS` (an Ollama setting that moves where model
files are stored).

### LLM notes with hosted APIs (optional)

```bash
# Claude (Anthropic API)
export ANTHROPIC_API_KEY=...        # Windows PowerShell: $env:ANTHROPIC_API_KEY="..."
python run_pipeline.py --llm-provider anthropic

# Any OpenAI-compatible service, e.g. Gemma through the Gemini API
export LLM_API_KEY=...
python run_pipeline.py --llm-provider openai --llm-model gemma-4-31b-it \
    --llm-base-url https://generativelanguage.googleapis.com/v1beta/openai
export LLM_DELAY_SECONDS=2          # pause between calls on free tiers
```

### Who gets a note, and how it is checked

`--llm-people` controls who gets a note: `top5` (default: the highest-risk 5% of the test set,
135 people, the same 5% review capacity used in the capacity results), `top10` (270 people),
`top20`, `all`, or a number. Responses are cached in
`artifacts/llm_cache.jsonl` per model, so rerunning never calls a model twice for the same person.

How a note is made and checked:
1. The LLM gets only facts: predicted risk, reference risk, rank, predicted cost, and the top
   4 raising and 2 lowering SHAP factors marked RAISES or LOWERS in percentage points. It never
   sees raw survey data. The prompts are saved in `outputs/tables/llm_prompt_*.txt`.
2. It must answer in JSON listing the factors it mentioned and their direction. Local servers
   receive the JSON schema, so the format is enforced while the model writes.
3. Each note is checked (seven automatic checks, defined in `llm_checks_explained.csv`): valid
   JSON, risk number matches, no factor outside the facts, no reversed direction (the "polarity"
   error reported by Lee et al., 2025), the top three raising factors listed, no causal or certain
   language, and (check 7) the top three raising factors named in the readable sentences
   themselves, not only in the JSON list. Check 7 is a keyword match and is approximate.
4. A failed note gets one corrective retry. If it still fails, the dashboard shows the SHAP
   summary instead and lists the problem.
5. The checks only show that a note agrees with its SHAP facts. Whether care managers find it
   clear and useful needs people: `docs/human_review_guide.md` describes a small blind review
   and `outputs/human_review/llm_note_rating_sheet.xlsx` is the sheet to fill in.

### Reading the top-50 and LLM tables

- `top50_review_test.csv`: if only 50 people from the test set could be reviewed, how many were
  hospitalized the next year when the 50 are chosen by the model, by the simple 3-variable
  baseline (age, prior hospital stays, prior spending), or at random. The random row is the
  expected value (50 x 8.9% = 4.4) with a 95% range of 1 to 9.
- `top50_overlap_test.csv`: who is on both lists, only the model's, only the baseline's.
- `top50_difference_ci_test.csv`: model minus baseline (+4 people) with a household-bootstrap
  95% interval (-4 to +11). The interval includes 0, so the advantage is suggestive, not proven.
- `top_k_sensitivity_test.csv`: the same comparison for lists of 25, 50, 100, 135 (top 5%) and 270.
- `llm_model_comparison_50people.csv`: three local LLMs on the 50 highest-risk people. "People
  tested" is the number of notes written (one per person). "Passed all 7 checks" is how many of
  those notes satisfied every automatic check, for example "35 of 50 (70%)" for llama3.1:8b. The
  next column counts the notes whose sentences name the top-3 raising factors (check 7).
- Retries: the 135-note tables (`llm_model_comparison.csv`, `llm_model_comparison_readable.csv`,
  `llm_fidelity_summary.csv`) record 0 retries because the first 50 notes were read from the cache
  of the 50-person run, where the retries took place (12 of 50 for qwen3.5:9b, all for an
  " = value" suffix after a correct factor name). Use `llm_model_comparison_50people.csv` for
  first-try and retry rates; the 135-note tables show only that every note passes the checks.
- `shap_*_03_waterfall_top_person.png`: the highest-prediction person for each model. Red bars raise
  the prediction and blue bars lower it.

## Flat export folder

Every run that includes the `dashboard` stage writes `outputs/pooled_outputs/`, a single flat
folder with the same file names and columns as the Colab notebook's `pooled_outputs`, plus the
SHAP, LLM and person-level files, so results can be shared or reloaded without the folder
structure:

| File | Columns / contents |
|---|---|
| `classification_predictions.csv` | DUPERSID, DUID, SOURCE_PANEL, LONGWT, Actual_discharge, Predicted_risk, Small_baseline_risk, person_id (test set) |
| `heldout_predictions.csv` | DUPERSID, DUID, SOURCE_PANEL, LONGWT, Actual_discharge, Predicted_risk, Actual_cost, MAE_model_cost, RMSE_model_cost, person_id |
| `classification_test.csv`, `capacity_test.csv`, `confusion_matrix.csv`, `classification_sensitivity.csv` | held-out classification results |
| `regression_test.csv`, `regression_weighted_test.csv` | held-out expenditure results |
| `classification_bootstrap_CI.csv`, `regression_bootstrap_CI.csv` | household-bootstrap 95% intervals |
| `persons.csv`, `shap_*.csv`, `llm_*.csv`, curve tables | dashboard extras; join on `person_id` |

DUPERSID and DUID are the public MEPS identifiers already in the released files.

## Reproducing the reported numbers

- Choices made on the validation set in the reported run (histogram gradient boosting, raw
  probabilities, threshold 0.09, CatBoost for MAE and Extra Trees for RMSE) are locked in
  `config.py`. The pipeline still recomputes the validation selection and warns if it differs.
  Use `--reselect` to let it choose again.
- `outputs/tables/verification_vs_report.csv` lists each reported held-out number (stored in
  `config.py`) next to the rerun value.
- Keep `scikit-learn==1.6.1`. Newer versions split the data differently with the same seed.
- The split files of the reported run (`split_assignments.csv`, `training_cv_assignments.csv`)
  are included in `data/splits/` and are reused when present. Delete them to create a new split.

## Outputs

`outputs/tables/` holds every evaluation table, `outputs/figures/` the figures, and
`outputs/dashboard/` the files the dashboard reads (listed with row counts in `_inventory.csv`).

| File | Contents |
|---|---|
| `persons.csv` | One row per eligible adult: split, labelled attributes, prior use, chronic conditions, predicted risk and cost, ranks, top 5/10/20% flags, observed year-2 outcomes |
| `capacity_test.csv`, `capacity_curve_test.csv` | Cases captured when reviewing the top k% |
| `classification_test.csv`, `classification_bootstrap_CI.csv` | Held-out metrics and 95% intervals |
| `roc_curve_test.csv`, `pr_curve_test.csv`, `calibration_curve_test.csv`, `confusion_matrix.csv` | Evaluation views |
| `regression_test.csv`, `cost_decile_calibration_test.csv`, `spending_concentration_test.csv` | Expenditure views |
| `subgroup_test.csv` | Metrics by sex, race/ethnicity, panel and age group |
| `shap_global_<model>.csv` | Overall feature importance (`risk`, `cost_mae`, `cost_rmse`) |
| `shap_local_<model>.csv` | Each test person's contribution from each feature |
| `shap_reasons_<model>.csv` | Top factors raising and lowering each prediction, as text (input for the LLM step) |
| `shap_fidelity.csv` | Additivity, background stability and permutation-agreement checks |
| `llm_narratives_risk.csv` | One plain-language note per prioritized person, with the facts given and each check result |
| `llm_fidelity_summary.csv` | Share of notes passing each check (dashboard model) |
| `llm_model_comparison.csv`, `llm_model_comparison_readable.csv` | Every LLM that ran, ranked by fidelity, with seconds per note (numbers / plain-language version) |
| `llm_checks_explained.csv` | What each automatic check asks, when it fails and why it matters |
| `llm_model_comparison_50people.csv` | The three-model comparison on the 50 highest-risk people (plain-language version) |
| `llm_narratives_all_models.csv` | Notes from every model, for side-by-side review |
| `top50_review_test.csv`, `top50_overlap_test.csv`, `top50_difference_ci_test.csv`, `top_k_sensitivity_test.csv` | Top-50 review: model vs baseline vs random, overlap, bootstrap interval for the gap, other list sizes (figure: `top50_review_test.png`) |
| `run_manifest.json` | Versions, locked choices, data hashes and verification results |

In the dashboard files, `person_id` (P00001...) replaces the MEPS IDs. The flat export folder and
`data/splits/` keep the public MEPS identifiers (DUPERSID, DUID). The mapping from `person_id` to
`DUPERSID` is written to `outputs/private/`, which is not committed.

## Method summary

- 30 year-1 predictors in six groups. Count and spending variables use `log1p`; survey special
  codes stay as separate categories; numeric imputation uses training medians with a missing
  indicator.
- 60/20/20 split grouped by household (dwelling unit), stratified by panel and outcome.
  Hyperparameters are tuned with three grouped folds inside training.
- Hospitalization: seven model families plus a soft-voting ensemble, selected by validation
  average precision; threshold chosen on validation with F2.
- Expenditure: six regressor families, one selected by validation MAE and one by validation
  RMSE, compared with median, mean and prior-year spending baselines.
- Uncertainty: 500 household-bootstrap replicates of the test set with models held fixed.
- SHAP: exact tree SHAP on the probability scale with a training-only background, summed back
  to the 30 original features; CatBoost's own SHAP for the cost model.
- LLM: structured prompt (persona, rules, three-step reasoning) over SHAP facts only, JSON
  output, seven automatic fidelity checks and one corrective retry; notes for the top 5% (135
  people) of the test set.

## Limitations

Results describe internal performance in a pooled survey sample. They do not establish clinical
benefit, transport to future panels, or complex-survey design-based confidence intervals.
Subgroup estimates for small groups are unstable and do not certify fairness. SHAP values
describe the model, not causes of hospitalization or spending. The automatic checks confirm a
note matches its SHAP facts; they do not measure whether care managers find it useful, which
needs human review (see `docs/human_review_guide.md`).

## License and data terms

The code and documentation are released under the MIT License (see `LICENSE`).

The MEPS public-use files are published by the Agency for Healthcare Research and Quality
(AHRQ, https://meps.ahrq.gov) and are not redistributed here: download them from the links in
[Data](#data) and follow AHRQ's data use terms. The repository contains only results derived from
them (predictions, SHAP values and summaries).
