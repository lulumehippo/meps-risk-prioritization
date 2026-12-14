"""Compare the reproduced held-out numbers with those quoted in the report."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import REPORTED_RESULTS, RunConfig
from .utils import log, save_table


def verify_against_report(cfg: RunConfig, cls: dict, exp: dict) -> pd.DataFrame:
    test = cls["test_table"].set_index("Model")
    winner = cls["locked"]["classifier"]
    cap = cls["capacity"].set_index("Fraction")
    cm = cls["confusion"]
    reg = exp["test_table"].set_index("Model")
    mae_name, rmse_name = exp["roles"]["MAE-selected"], exp["roles"]["RMSE-selected"]
    observed = {
        "test_AUROC": test.loc[winner, "AUROC"], "test_AP": test.loc[winner, "AP"],
        "test_Brier": test.loc[winner, "Brier"],
        "baseline_test_AUROC": test.loc["Small logistic baseline", "AUROC"],
        "baseline_test_AP": test.loc["Small logistic baseline", "AP"],
        "top5_cases": cap.loc[0.05, "Cases"], "top10_cases": cap.loc[0.1, "Cases"],
        "top20_cases": cap.loc[0.2, "Cases"],
        "threshold_flagged": int(cm[0, 1] + cm[1, 1]), "threshold_true_positives": int(cm[1, 1]),
        "MAE_model_test_MAE": reg.loc[mae_name, "MAE"], "RMSE_model_test_RMSE": reg.loc[rmse_name, "RMSE"],
        "RMSE_model_total_ratio": reg.loc[rmse_name, "Predicted_to_actual_total"],
        "MAE_model_total_ratio": reg.loc[mae_name, "Predicted_to_actual_total"],
    }
    rows = []
    for key, expected in REPORTED_RESULTS.items():
        got = float(np.ravel(observed[key])[0])   # a Series if the winner is also a baseline (QUICK runs)
        tol = 0.0 if isinstance(expected, int) else max(abs(expected) * 0.003, 0.0006)
        rows.append({"metric": key, "reported": expected, "reproduced": got,
                     "difference": got - expected, "match": abs(got - expected) <= tol})
    table = pd.DataFrame(rows)
    save_table(table, cfg.tables / "verification_vs_report.csv")
    if cfg.profile != "FULL":
        log("Verification table written (QUICK profile: differences are expected).")
    elif table.match.all():
        log("VERIFIED: all reproduced held-out numbers match the report.")
    else:
        log("WARNING: some numbers differ from the report:\n" +
            table[~table.match].to_string(index=False) +
            "\nCheck package versions (requirements.txt) and copy the original split files into data/splits/.")
    return table
