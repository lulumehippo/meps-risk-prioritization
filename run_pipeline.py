"""Command-line entry point.

Examples
--------
python run_pipeline.py                         # full run: models, SHAP, LLM notes, dashboard files
python run_pipeline.py --profile QUICK         # fast smoke run, not for reporting
python run_pipeline.py --stages explain narrate dashboard   # reuse saved models
python run_pipeline.py --stages narrate dashboard --llm-provider ollama --llm-model qwen3.5:9b
python run_pipeline.py --stages narrate dashboard --llm-provider ollama \
       --llm-models qwen3.5:9b,gemma3:12b,llama3.1:8b --llm-people 50     # compare local models
python run_pipeline.py --llm-check --llm-provider ollama --llm-models qwen3.5:9b   # test the LLM setup
python run_pipeline.py --reselect              # re-select models instead of the locked choices
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from meps_risk.config import RunConfig  # noqa: E402
from meps_risk.narrate import PROVIDERS, LLMError, check_llm_setup  # noqa: E402
from meps_risk.pipeline import STAGES, run  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--profile", default="FULL", choices=["FULL", "QUICK"])
    p.add_argument("--stages", nargs="+", default=list(STAGES), choices=list(STAGES))
    p.add_argument("--data-dir", default="data/raw")
    p.add_argument("--split-dir", default="data/splits")
    p.add_argument("--processed-dir", default="data/processed")
    p.add_argument("--out-dir", default="outputs")
    p.add_argument("--artifact-dir", default="artifacts")
    p.add_argument("--reselect", action="store_true", help="ignore the choices locked in the report run")
    p.add_argument("--no-shap", action="store_true")
    p.add_argument("--shap-split", default="test", choices=["test", "validation", "all"])
    p.add_argument("--shap-background", type=int, default=200)
    p.add_argument("--skip-shape-check", action="store_true", help="allow non-official input files")
    p.add_argument("--llm-provider", default="auto", choices=list(PROVIDERS))
    p.add_argument("--llm-model", default=None, help="one model, e.g. qwen3.5:9b")
    p.add_argument("--llm-models", default=None, help="comma list of models to compare in one run")
    p.add_argument("--llm-active", default=None, help="model whose notes the dashboard shows (default: best)")
    p.add_argument("--llm-base-url", default=None, help="server URL if not the provider's default")
    p.add_argument("--llm-check", action="store_true", help="only test the LLM setup with one fake person")
    p.add_argument("--llm-people", default="top5", help="top5 (default, 135 people) | top10 | top20 | all | N (test set)")
    p.add_argument("--rebuild-cohort", action="store_true", help="ignore data/processed/cohort.pkl")
    a = p.parse_args(argv)
    cfg = RunConfig(data_dir=Path(a.data_dir), split_dir=Path(a.split_dir),
                    processed_dir=Path(a.processed_dir), out_dir=Path(a.out_dir),
                    artifact_dir=Path(a.artifact_dir), profile=a.profile,
                    use_locked_choices=not a.reselect, check_raw_shapes=not a.skip_shape_check,
                    run_shap=not a.no_shap, shap_explain_split=a.shap_split,
                    shap_background_rows=a.shap_background, llm_provider=a.llm_provider,
                    llm_model=a.llm_model, llm_models=a.llm_models, llm_active=a.llm_active,
                    llm_base_url=a.llm_base_url, llm_people=a.llm_people)
    try:
        if a.llm_check:
            check_llm_setup(cfg)
            return
        run(cfg, stages=a.stages, rebuild_cohort=a.rebuild_cohort)
    except LLMError as exc:
        sys.exit(f"\nLLM problem: {exc}\nModels and SHAP results are saved; fix this and rerun with "
                 f"--stages narrate dashboard")


if __name__ == "__main__":
    main()
