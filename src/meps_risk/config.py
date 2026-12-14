"""Project constants and run configuration.

Everything that defines the experiment (features, seeds, search budgets and the
choices locked in the reported run) lives here so the rest of the code never
hard-codes it.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path

SEED = 606

# ----------------------------------------------------------------------------
# Data sources
# ----------------------------------------------------------------------------
PANELS = {
    27: {"file": "252", "label": "Panel 27: 2022 to 2023", "years": "2022-2023",
         "expected_shape": (8292, 2648)},
    28: {"file": "257", "label": "Panel 28: 2023 to 2024", "years": "2023-2024",
         "expected_shape": (8872, 2837)},
}
MEPS_URL = "https://meps.ahrq.gov/mepsweb/data_files/pufs/h{n}/h{n}dta.zip"

# ----------------------------------------------------------------------------
# Feature allowlist: 30 year-1 (or earlier-round) predictors
# ----------------------------------------------------------------------------
COUNTS = ["IPDISY1", "ERTOTY1", "RXTOTY1", "OBTOTVY1", "OPTOTVY1", "DVTOTY1"]
DIAGNOSES = ["HIBPDXY1", "CHDDXY1", "ANGIDXY1", "MIDXY1", "OHRTDXY1", "STRKDXY1",
             "EMPHDXY1", "CHOLDXY1", "CANCERY1", "DIABDXY1_M18", "ASTHDXY1", "ARTHDXY1"]
CATEGORIES = ["SEX", "REGIONY1", "POVCATY1", "INSURCY1", "MARRYY1X",
              "RTHLTH2", "MNHLTH2", "ADLHLP1", "IADLHP1"]
NUMERIC = ["AGEY1X", "FAMSY1", "Log_TOTEXPY1"] + ["Log_" + c for c in COUNTS]
CAT_FEATURES = CATEGORIES + DIAGNOSES
FEATURES = NUMERIC + CAT_FEATURES
SMALL_BASELINE_FEATURES = ["AGEY1X", "Log_IPDISY1", "Log_TOTEXPY1"]

# Raw columns kept for the dashboard (filters, display, audit). Never predictors
# unless they also appear in FEATURES.
ATTRIBUTE_COLUMNS = ["DUPERSID", "DUID", "SOURCE_PANEL", "LONGWT", "ALL5RDS",
                     "VARSTR", "VARPSU", "RACETHX", "AGEY1X", "TOTEXPY1",
                     "IPDISY2", "TOTEXPY2"] + COUNTS + CATEGORIES + DIAGNOSES
LABELLED_COLUMNS = CAT_FEATURES + ["RACETHX"]

FEATURE_TITLES = {
    "AGEY1X": "Age at year-1 end", "FAMSY1": "Year-1 family size",
    "Log_TOTEXPY1": "Prior-year total expenditure",
    "Log_IPDISY1": "Prior-year hospital discharges",
    "Log_ERTOTY1": "Prior-year emergency visits",
    "Log_RXTOTY1": "Prior-year prescriptions incl. refills",
    "Log_OBTOTVY1": "Prior-year office-based visits",
    "Log_OPTOTVY1": "Prior-year outpatient visits",
    "Log_DVTOTY1": "Prior-year dental visits",
    "SEX": "Sex", "REGIONY1": "Census region", "POVCATY1": "Family income vs poverty line",
    "INSURCY1": "Insurance coverage", "MARRYY1X": "Marital status",
    "RTHLTH2": "Perceived physical health", "MNHLTH2": "Perceived mental health",
    "ADLHLP1": "Needs help with daily activities (ADL)",
    "IADLHP1": "Needs help with instrumental activities (IADL)",
    "HIBPDXY1": "High blood pressure", "CHDDXY1": "Coronary heart disease",
    "ANGIDXY1": "Angina", "MIDXY1": "Heart attack", "OHRTDXY1": "Other heart disease",
    "STRKDXY1": "Stroke", "EMPHDXY1": "Emphysema", "CHOLDXY1": "High cholesterol",
    "CANCERY1": "Cancer", "DIABDXY1_M18": "Diabetes", "ASTHDXY1": "Asthma",
    "ARTHDXY1": "Arthritis",
}

# ----------------------------------------------------------------------------
# Choices locked on VALIDATION data in the reported run.
# With use_locked_choices=True the pipeline refits everything but keeps these
# choices, so the final numbers match the report even if a near-tie (e.g.
# validation AP 0.2603 vs 0.2598) flips on a different machine. The fresh
# selection is still computed and saved for transparency.
# ----------------------------------------------------------------------------
LOCKED_CHOICES = {
    "classifier": "Histogram boosting",
    "calibration": False,
    "threshold": 0.09,
    "small_baseline_threshold": 0.09,
    "regression_MAE_winner": "CatBoost | CV-MAE",
    "regression_RMSE_winner": "Extra Trees | CV-MAE",
}

# Held-out results quoted in the report and slides; used by verify.py.
REPORTED_RESULTS = {
    "test_AUROC": 0.7867, "test_AP": 0.2765, "test_Brier": 0.0721,
    "baseline_test_AUROC": 0.7451, "baseline_test_AP": 0.2534,
    "top10_cases": 86, "top5_cases": 50, "top20_cases": 130,
    "threshold_flagged": 841, "threshold_true_positives": 164,
    "MAE_model_test_MAE": 7496.9, "RMSE_model_test_RMSE": 22270.4,
    "RMSE_model_total_ratio": 1.033, "MAE_model_total_ratio": 0.576,
}


@dataclass
class RunConfig:
    data_dir: Path = Path("data/raw")
    split_dir: Path = Path("data/splits")
    processed_dir: Path = Path("data/processed")
    out_dir: Path = Path("outputs")
    artifact_dir: Path = Path("artifacts")
    profile: str = "FULL"                # FULL reproduces the report; QUICK is a smoke test
    use_locked_choices: bool = True
    check_raw_shapes: bool = True
    search_iter_classification: int = 12
    search_iter_regression: int = 8
    n_bootstrap: int = 500
    model_threads: int = 2
    shap_background_rows: int = 200
    shap_explain_split: str = "test"     # who gets individual explanations
    fidelity_rows: int = 40              # permutation cross-check rows (0 = skip)
    run_shap: bool = True
    # LLM narratives (stage "narrate"): turn each person's SHAP factors into plain language
    llm_provider: str = "auto"           # auto | ollama | lmstudio | llamacpp | vllm | anthropic | openai | template | none
    llm_model: str | None = None         # one model; None -> provider default (see narrate.py)
    llm_models: str | None = None        # comma list to compare, e.g. "qwen3.5:9b,gemma3:12b"
    llm_active: str | None = None        # model whose notes go to the dashboard (default: best)
    llm_base_url: str | None = None      # OpenAI-compatible endpoint
    llm_people: str = "top5"             # top5 | top10 | top20 | all | an integer N (test set)
    llm_temperature: float = 0.0

    def apply_profile(self) -> "RunConfig":
        self.profile = self.profile.upper()
        if self.profile == "QUICK":
            self.search_iter_classification = 3
            self.search_iter_regression = 3
            self.n_bootstrap = 100
            self.shap_background_rows = 50
            self.fidelity_rows = 10
            if self.llm_people not in ("top5",) and not str(self.llm_people).isdigit():
                self.llm_people = "top5"
            # QUICK skips some model families, so the locked winners may not exist.
            self.use_locked_choices = False
        elif self.profile != "FULL":
            raise ValueError("profile must be FULL or QUICK")
        for name in ["data_dir", "split_dir", "processed_dir", "out_dir", "artifact_dir"]:
            setattr(self, name, Path(getattr(self, name)))
        return self

    # Output folders -------------------------------------------------------
    @property
    def tables(self) -> Path: return self.out_dir / "tables"
    @property
    def figures(self) -> Path: return self.out_dir / "figures"
    @property
    def dashboard(self) -> Path: return self.out_dir / "dashboard"
    @property
    def private(self) -> Path: return self.out_dir / "private"
    @property
    def checkpoints(self) -> Path: return self.artifact_dir / "checkpoints"
    @property
    def models(self) -> Path: return self.artifact_dir / "models"

    def make_dirs(self) -> None:
        for d in [self.data_dir, self.split_dir, self.processed_dir, self.tables,
                  self.figures, self.dashboard, self.private, self.checkpoints, self.models]:
            d.mkdir(parents=True, exist_ok=True)

    def to_dict(self) -> dict:
        return {k: str(v) if isinstance(v, Path) else v for k, v in asdict(self).items()}
