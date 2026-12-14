"""Household-grouped train/validation/test split and training CV folds.

If data/splits/split_assignments.csv and training_cv_assignments.csv exist they
are reused (copy them from the original Colab run's pooled_outputs folder for an
exact reproduction). Otherwise they are created with the original seeds and
saved. scikit-learn 1.6.1 is pinned because later versions changed the
StratifiedGroupKFold shuffle and would create different partitions.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from .config import SEED, RunConfig
from .utils import log, save_table


def make_splits(cfg: RunConfig, cohort: dict) -> dict:
    pooled, X, y = cohort["pooled"], cohort["X"], cohort["y"]
    groups = pooled.DUID.astype(str)
    strata = pooled.SOURCE_PANEL.astype(str) + "_" + y.astype(str)
    ids = pooled.DUPERSID.astype(str)

    split_path = cfg.split_dir / "split_assignments.csv"
    if split_path.exists():
        saved = pd.read_csv(split_path, dtype={"DUPERSID": str, "DUID": str})
        if not saved.DUPERSID.is_unique or set(saved.DUPERSID) != set(ids):
            raise ValueError("Saved split does not match this cohort.")
        labels = ids.map(saved.set_index("DUPERSID")["split"])
        if labels.isna().any() or set(labels) != {"train", "validation", "test"}:
            raise ValueError("Invalid saved partition labels")
        train_idx = np.flatnonzero(labels.eq("train"))
        val_idx = np.flatnonzero(labels.eq("validation"))
        test_idx = np.flatnonzero(labels.eq("test"))
        log("REUSED saved partition:", split_path)
    else:
        outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
        development_idx, test_idx = next(outer.split(X, strata, groups))
        inner = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=SEED + 1)
        train_local, val_local = next(inner.split(X.iloc[development_idx],
                                                  strata.iloc[development_idx],
                                                  groups.iloc[development_idx]))
        train_idx, val_idx = development_idx[train_local], development_idx[val_local]
        log("CREATED partitions with seed", SEED)

    split_indices = {"train": train_idx, "validation": val_idx, "test": test_idx}
    for a, b in [("train", "validation"), ("train", "test"), ("validation", "test")]:
        assert set(groups.iloc[split_indices[a]]).isdisjoint(groups.iloc[split_indices[b]])
    assert len(set(np.concatenate(list(split_indices.values())))) == len(X)

    assignments = pooled[["DUPERSID", "DUID", "SOURCE_PANEL"]].copy()
    assignments["split"] = ""
    rows = []
    for name, idx in split_indices.items():
        assignments.loc[idx, "split"] = name
        rows.append({"split": name, "adults": len(idx), "fraction": len(idx) / len(X),
                     "households": groups.iloc[idx].nunique(), "cases": int(y.iloc[idx].sum()),
                     "case_rate": float(y.iloc[idx].mean()),
                     "panel27": int(pooled.SOURCE_PANEL.iloc[idx].eq(27).sum()),
                     "panel28": int(pooled.SOURCE_PANEL.iloc[idx].eq(28).sum())})
    summary = pd.DataFrame(rows)
    save_table(assignments, split_path)
    save_table(summary, cfg.tables / "split_summary.csv")

    # Training CV folds (3 grouped folds)
    X_train, y_train, g_train = X.iloc[train_idx], y.iloc[train_idx], groups.iloc[train_idx]
    train_ids = ids.iloc[train_idx]
    cv_path = cfg.split_dir / "training_cv_assignments.csv"
    if cv_path.exists():
        saved_cv = pd.read_csv(cv_path, dtype={"DUPERSID": str})
        if not saved_cv.DUPERSID.is_unique or set(saved_cv.DUPERSID) != set(train_ids):
            raise ValueError("Saved training folds do not match the training partition")
        fold_labels = train_ids.map(saved_cv.set_index("DUPERSID")["fold"]).to_numpy()
        tuning_cv = [(np.flatnonzero(fold_labels != f), np.flatnonzero(fold_labels == f))
                     for f in range(3)]
        log("REUSED saved training folds:", cv_path)
    else:
        tuning_cv = list(StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED + 2)
                         .split(X_train, y_train, g_train))
        fold_labels = np.full(len(train_idx), -1, dtype=int)
        for f, (_, va) in enumerate(tuning_cv):
            fold_labels[va] = f
        save_table(pd.DataFrame({"DUPERSID": train_ids.to_numpy(), "fold": fold_labels}), cv_path)
    for a, b in tuning_cv:
        assert set(g_train.iloc[a]).isdisjoint(set(g_train.iloc[b]))

    log("Split sizes:", {k: len(v) for k, v in split_indices.items()})
    return {"indices": split_indices, "tuning_cv": tuning_cv, "groups": groups,
            "summary": summary, "labels": assignments.split.to_numpy()}
