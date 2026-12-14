"""End-to-end smoke test on FAKE MEPS-like data (about 3-5 minutes).

    python tests/smoke_test.py

Proves the code runs and writes every dashboard file. The numbers mean nothing.
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from make_synthetic_meps import write  # noqa: E402
from meps_risk.config import RunConfig  # noqa: E402
from meps_risk.pipeline import run  # noqa: E402

BASE = ROOT / "tests" / "_synthetic"
EXPECTED = ["persons.csv", "run_manifest.json", "capacity_curve_test.csv", "roc_curve_test.csv",
            "shap_global_risk.csv", "shap_local_risk.csv", "shap_reasons_risk.csv",
            "shap_global_cost_mae.csv", "shap_global_cost_rmse.csv", "shap_fidelity.csv",
            "llm_narratives_risk.csv", "llm_fidelity_summary.csv", "top50_review_test.csv"]


def main():
    shutil.rmtree(BASE, ignore_errors=True)
    write(BASE / "raw", n=3000)
    cfg = RunConfig(data_dir=BASE / "raw", split_dir=BASE / "splits", processed_dir=BASE / "processed",
                    out_dir=BASE / "outputs", artifact_dir=BASE / "artifacts", profile="QUICK",
                    check_raw_shapes=False, llm_provider="template")
    run(cfg)
    missing = [f for f in EXPECTED if not (cfg.dashboard / f).exists()]
    assert not missing, f"Missing dashboard files: {missing}"
    pooled = cfg.out_dir / "pooled_outputs"
    needed = ["classification_predictions.csv", "heldout_predictions.csv", "classification_test.csv",
              "capacity_test.csv", "regression_test.csv", "confusion_matrix.csv",
              "classification_bootstrap_CI.csv", "regression_bootstrap_CI.csv"]
    missing = [f for f in needed if not (pooled / f).exists()]
    assert not missing, f"Missing pooled_outputs files: {missing}"
    print("\nSMOKE TEST PASSED. Outputs in", cfg.out_dir.resolve())


if __name__ == "__main__":
    main()
