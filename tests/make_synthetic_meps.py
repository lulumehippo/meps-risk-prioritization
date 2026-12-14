"""Write small FAKE MEPS-like Stata files so the pipeline can be smoke-tested
without downloading the real data. Numbers produced from these files are
meaningless; they only prove the code runs end to end.

    python tests/make_synthetic_meps.py --out tests/_synthetic/raw
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

DIAG = ["HIBPDXY1", "CHDDXY1", "ANGIDXY1", "MIDXY1", "OHRTDXY1", "STRKDXY1", "EMPHDXY1",
        "CHOLDXY1", "CANCERY1", "DIABDXY1_M18", "ASTHDXY1", "ARTHDXY1"]
LABELS = {
    "SEX": {1: "1 MALE", 2: "2 FEMALE"},
    "REGIONY1": {-1: "-1 INAPPLICABLE", 1: "1 NORTHEAST", 2: "2 MIDWEST", 3: "3 SOUTH", 4: "4 WEST"},
    "POVCATY1": {1: "1 POOR/NEGATIVE", 2: "2 NEAR POOR", 3: "3 LOW INCOME", 4: "4 MIDDLE INCOME", 5: "5 HIGH INCOME"},
    "INSURCY1": {1: "1 <65 ANY PRIVATE", 2: "2 <65 PUBLIC ONLY", 3: "3 <65 UNINSURED", 4: "4 65+ EDITED MEDICARE ONLY",
                 5: "5 65+ EDITED MEDICARE AND PRIVATE", 6: "6 65+ EDITED MEDICARE AND OTH PUB ONLY"},
    "MARRYY1X": {-1: "-1 INAPPLICABLE", 1: "1 MARRIED", 2: "2 WIDOWED", 3: "3 DIVORCED", 5: "5 NEVER MARRIED"},
    "RTHLTH2": {-1: "-1 INAPPLICABLE", -8: "-8 DK", 1: "1 EXCELLENT", 2: "2 VERY GOOD", 3: "3 GOOD", 4: "4 FAIR", 5: "5 POOR"},
    "MNHLTH2": {-1: "-1 INAPPLICABLE", 1: "1 EXCELLENT", 2: "2 VERY GOOD", 3: "3 GOOD", 4: "4 FAIR", 5: "5 POOR"},
    "ADLHLP1": {-1: "-1 INAPPLICABLE", 1: "1 YES", 2: "2 NO"},
    "IADLHP1": {-1: "-1 INAPPLICABLE", 1: "1 YES", 2: "2 NO"},
    "RACETHX": {1: "1 HISPANIC", 2: "2 NON-HISPANIC WHITE ONLY", 3: "3 NON-HISPANIC BLACK ONLY",
                4: "4 NON-HISPANIC ASIAN ONLY", 5: "5 NON-HISPANIC OTHER RACE OR MULTIPLE RACE"},
}
for d in DIAG:
    LABELS[d] = {-1: "-1 INAPPLICABLE", -7: "-7 REFUSED", -8: "-8 DK", 1: "1 YES", 2: "2 NO"}


def panel(n: int, panel_no: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    hh = np.repeat(np.arange(n), rng.integers(1, 4, n))[:n]
    df = pd.DataFrame({"DUID": (panel_no * 100000 + hh).astype(np.int32)})
    df["PID"] = df.groupby("DUID").cumcount().astype(np.int16) + 101
    df["DUPERSID"] = df.DUID.astype(str) + df.PID.astype(str)
    df["PANEL"] = np.int8(panel_no)
    df["YEARIND"] = rng.choice([1, 2, 3], n, p=[.96, .02, .02]).astype(np.int8)
    df["ALL5RDS"] = rng.choice([0, 1], n, p=[.05, .95]).astype(np.int8)
    age = rng.integers(0, 86, n)
    df["AGEY1X"] = age.astype(np.int16)
    df["FAMSY1"] = np.where(rng.random(n) < .07, -1, rng.integers(1, 7, n)).astype(np.int16)
    frail = rng.gamma(1.0, 1.0, n) * (1 + age / 60)
    for col, scale in [("IPDISY1", .08), ("ERTOTY1", .25), ("RXTOTY1", 6), ("OBTOTVY1", 4),
                       ("OPTOTVY1", .6), ("DVTOTY1", .8)]:
        df[col] = rng.poisson(scale * frail).astype(np.int16)
    df["TOTEXPY1"] = np.round(rng.gamma(.6, 4000, n) * frail).astype(np.int32)
    risk = 1 / (1 + np.exp(-(-3.4 + .9 * np.log1p(df.IPDISY1) + .5 * np.log1p(df.ERTOTY1) + .02 * (age - 45))))
    df["IPDISY2"] = (rng.random(n) < risk).astype(np.int16) * rng.integers(1, 3, n)
    df["TOTEXPY2"] = np.round(.6 * df.TOTEXPY1 + rng.gamma(.5, 5000, n) + 20000 * (df.IPDISY2 > 0)).astype(np.int32)
    missing = df.YEARIND.ne(1).to_numpy()
    df.loc[missing, ["IPDISY2", "TOTEXPY2"]] = -1
    for col, labels in LABELS.items():
        codes = [c for c in labels if c >= 1]
        df[col] = rng.choice(codes, n).astype(np.int8)
        if col in DIAG:
            df.loc[age < 18, col] = -1
            df.loc[rng.random(n) < .01, col] = -8
    df["LONGWT"] = np.where(rng.random(n) < .01, 0, rng.uniform(5000, 90000, n))
    df["VARSTR"] = rng.integers(2000, 2100, n).astype(np.int16)
    df["VARPSU"] = rng.integers(1, 3, n).astype(np.int8)
    return df


def write(out: Path, n: int = 3000) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for number, panel_no, seed in [("252", 27, 1), ("257", 28, 2)]:
        df = panel(n, panel_no, seed)
        variable_labels = {"AGEY1X": "AGE AS OF 12/31 (EDITED/IMPUTED)", "TOTEXPY1": "TOTAL HEALTH CARE EXP"}
        df.to_stata(out / f"h{number}.dta", write_index=False, version=118,
                    value_labels={k: v for k, v in LABELS.items()}, variable_labels=variable_labels)
    print("Synthetic MEPS-like files written to", out.resolve())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="tests/_synthetic/raw")
    ap.add_argument("--n", type=int, default=3000)
    a = ap.parse_args()
    write(Path(a.out), a.n)
