"""Download/load MEPS panels and build the pooled adult modeling cohort.

The cohort logic is identical to the reported notebook (Part B), so row order,
features and targets match exactly.
"""
from __future__ import annotations

import hashlib
import pickle
import re
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from .config import (ATTRIBUTE_COLUMNS, CAT_FEATURES, CATEGORIES, COUNTS, DIAGNOSES,
                     FEATURES, FEATURE_TITLES, LABELLED_COLUMNS, MEPS_URL, NUMERIC,
                     PANELS, RunConfig)
from .utils import log, save_table, write_json

SPECIAL_CODES = {-1: "inapplicable", -7: "refused", -8: "dont_know",
                 -9: "not_ascertained", -15: "not_computable"}


# ----------------------------------------------------------------------------
# Raw files
# ----------------------------------------------------------------------------
def _ssl_context():
    """Use certifi's certificates when available: python.org installs on macOS ship without any."""
    import ssl
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def _ensure_dta(cfg: RunConfig, number: str) -> Path:
    dta = cfg.data_dir / f"h{number}.dta"
    if dta.exists():
        return dta
    archive = cfg.data_dir / f"h{number}dta.zip"
    if not archive.exists():
        url = MEPS_URL.format(n=number)
        log("Downloading", url)
        partial = archive.with_suffix(".part")
        try:
            with urllib.request.urlopen(url, timeout=120, context=_ssl_context()) as r, partial.open("wb") as f:
                while chunk := r.read(1024 * 1024):
                    f.write(chunk)
        except Exception as exc:
            partial.unlink(missing_ok=True)
            raise SystemExit(
                f"\nCould not download {url}\n({exc})\n\n"
                f"Fix one of these ways, then run again:\n"
                f"  1. pip install certifi   (fixes certificate errors on macOS)\n"
                f"  2. Download the file in a browser and put h{number}dta.zip in {cfg.data_dir.resolve()}\n") from None
        partial.replace(archive)
    with zipfile.ZipFile(archive) as z:
        names = [n for n in z.namelist() if n.lower().endswith(".dta")]
        if len(names) != 1:
            raise RuntimeError(f"Expected one .dta file inside {archive}, found {names}")
        dta.write_bytes(z.read(names[0]))
    return dta


def load_panel(cfg: RunConfig, panel: int):
    spec = PANELS[panel]
    dta = _ensure_dta(cfg, spec["file"])
    with pd.io.stata.StataReader(dta) as reader:
        variable_labels = reader.variable_labels()
        frame = reader.read(convert_categoricals=False)
    if cfg.check_raw_shapes and frame.shape != spec["expected_shape"]:
        raise ValueError(f"HC-{spec['file']} shape {frame.shape} != {spec['expected_shape']}")
    if not frame.DUPERSID.is_unique:
        raise ValueError("DUPERSID is not unique")
    digest = hashlib.sha256(dta.read_bytes()).hexdigest()
    log(f"HC-{spec['file']}: {frame.shape}; sha256 {digest[:16]}...")
    return frame, variable_labels, digest


# ----------------------------------------------------------------------------
# Cleaning helpers (unchanged from the reported notebook)
# ----------------------------------------------------------------------------
def clean_nonnegative(series: pd.Series) -> pd.Series:
    v = pd.to_numeric(series, errors="coerce").astype(float)
    return v.where(v >= 0)


def category_codes(series: pd.Series, diagnosis: bool = False) -> pd.Series:
    v = pd.to_numeric(series, errors="coerce")
    mapping = dict(SPECIAL_CODES)
    if diagnosis:
        mapping.update({1: "yes", 2: "no"})

    def label(x):
        if pd.isna(x):
            return "missing"
        if x in mapping:
            return mapping[x]
        if x < 0:
            return "reserved_" + str(int(x))
        if diagnosis:
            raise ValueError(f"Unexpected diagnosis code {x}")
        return str(int(x))
    return v.map(label)


def make_cohort(raw: pd.DataFrame, name: str):
    both = raw.YEARIND.eq(1)
    adult = clean_nonnegative(raw.AGEY1X).ge(18)
    observed = clean_nonnegative(raw.IPDISY2).notna() & clean_nonnegative(raw.TOTEXPY2).notna()
    weight_ok = raw.LONGWT.gt(0)
    keep = both & adult & observed & weight_ok
    data = raw.loc[keep].copy().reset_index(drop=True)
    flow = {"panel": name, "original": len(raw), "both_years": int(both.sum()),
            "both_years_adult_known_age": int((both & adult).sum()),
            "final": len(data), "all5_subset": int(data.ALL5RDS.eq(1).sum())}
    X = pd.DataFrame(index=data.index)
    X["AGEY1X"] = clean_nonnegative(data.AGEY1X)
    X["FAMSY1"] = clean_nonnegative(data.FAMSY1)
    X["Log_TOTEXPY1"] = np.log1p(clean_nonnegative(data.TOTEXPY1))
    for col in COUNTS:
        X["Log_" + col] = np.log1p(clean_nonnegative(data[col]))
    for col in CATEGORIES:
        X[col] = category_codes(data[col])
    for col in DIAGNOSES:
        X[col] = category_codes(data[col], diagnosis=True)
    X = X[FEATURES]
    y = (data.IPDISY2 > 0).astype(int)
    cost = data.TOTEXPY2.astype(float)
    assert X.index.equals(y.index) and y.notna().all() and cost.notna().all()
    assert (X[NUMERIC].ge(0) | X[NUMERIC].isna()).all().all()
    assert not any("Y2" in c for c in X.columns)
    flow.update({"hospitalizations": int(y.sum()), "rate": float(y.mean()),
                 "weighted_rate": float(np.average(y, weights=data.LONGWT))})
    return data, X, y, cost, flow


_ABBREVIATIONS = {"DK": "Don't know", "INAPPLICABLE": "Inapplicable"}


def _clean_label(text: str) -> str:
    text = re.sub(r"^-?\d+\s+", "", str(text)).strip()
    if text in _ABBREVIATIONS:
        return _ABBREVIATIONS[text]
    return text[:1].upper() + text[1:].lower() if text.isupper() else text


def _category_labels(dta: Path, panel: int) -> pd.DataFrame:
    """Official MEPS value labels for each model category string."""
    available = [c for c in LABELLED_COLUMNS]
    try:
        codes = pd.read_stata(dta, columns=available, convert_categoricals=False)
        named = pd.read_stata(dta, columns=available, convert_categoricals=True)
    except Exception as exc:  # non-unique labels etc.: fall back to raw codes
        log("Value-label read failed for", dta.name, "-", type(exc).__name__)
        return pd.DataFrame()
    rows = []
    for col in available:
        frame = pd.DataFrame({"original_code": codes[col],
                              "official_label": named[col].astype(str)})
        if col in CAT_FEATURES:
            frame["model_value"] = category_codes(codes[col], diagnosis=col in DIAGNOSES)
        else:
            frame["model_value"] = pd.to_numeric(codes[col], errors="coerce").astype("Int64").astype(str)
        frame = frame.drop_duplicates().assign(feature=col, panel=panel)
        rows.append(frame)
    out = pd.concat(rows, ignore_index=True)
    out["display_label"] = out.official_label.map(_clean_label)
    return out


# ----------------------------------------------------------------------------
# Public entry point
# ----------------------------------------------------------------------------
def load_cohort(cfg: RunConfig, use_cache: bool = True) -> dict:
    """Return the pooled cohort (cached as a pickle after the first build)."""
    cache = cfg.processed_dir / "cohort.pkl"
    if use_cache and cache.exists():
        with cache.open("rb") as f:
            cohort = pickle.load(f)
        log("Loaded cached cohort:", cohort["X"].shape)
        return cohort

    parts, flows, dictionary_rows, label_frames, hashes = [], [], [], [], {}
    raw_labels = {}
    for panel, spec in PANELS.items():
        raw, var_labels, digest = load_panel(cfg, panel)
        hashes[f"HC-{spec['file']}"] = digest
        raw_labels[panel] = var_labels
        data, X, y, cost, flow = make_cohort(raw, spec["label"])
        parts.append((panel, data, X, y, cost))
        flows.append(flow)
        label_frames.append(_category_labels(cfg.data_dir / f"h{spec['file']}.dta", panel))
        del raw
    ids27 = set(parts[0][1].DUPERSID)
    if not ids27.isdisjoint(set(parts[1][1].DUPERSID)):
        raise ValueError("Person IDs overlap between panels")

    pooled = pd.concat([d.assign(SOURCE_PANEL=p) for p, d, *_ in parts], ignore_index=True)
    X = pd.concat([x for _, _, x, _, _ in parts], ignore_index=True)
    y = pd.concat([v for *_, v, _ in parts], ignore_index=True)
    cost = pd.concat([c for *_, c in parts], ignore_index=True)
    assert pooled.DUPERSID.is_unique and X.index.equals(y.index) and y.index.equals(cost.index)

    for col in FEATURES:
        source = col.removeprefix("Log_")
        treatment = ("log1p; median imputation" if col.startswith("Log_") else
                     "numeric; median imputation" if col in NUMERIC else
                     "one-hot category; explicit special codes")
        dictionary_rows.append({
            "feature": col, "source_variable": source, "display_name": FEATURE_TITLES[col],
            "feature_type": "numeric" if col in NUMERIC else "categorical",
            "HC252_label": raw_labels[27].get(source, ""),
            "HC257_label": raw_labels[28].get(source, ""), "treatment": treatment})
    dictionary = pd.DataFrame(dictionary_rows)
    labels = pd.concat(label_frames, ignore_index=True) if any(len(f) for f in label_frames) else pd.DataFrame(
        columns=["original_code", "official_label", "model_value", "feature", "panel", "display_label"])

    keep = [c for c in ATTRIBUTE_COLUMNS if c in pooled.columns]
    cohort = {"pooled": pooled[keep].copy(), "X": X, "y": y, "cost": cost,
              "flow": pd.DataFrame(flows), "dictionary": dictionary,
              "category_labels": labels, "data_sha256": hashes}
    cfg.processed_dir.mkdir(parents=True, exist_ok=True)
    with cache.open("wb") as f:
        pickle.dump(cohort, f)
    save_table(cohort["flow"], cfg.tables / "cohort_flow.csv")
    save_table(dictionary, cfg.tables / "feature_dictionary.csv")
    save_table(labels, cfg.tables / "category_value_labels.csv")
    write_json(cfg.tables / "data_hashes.json", hashes)
    log("Pooled cohort:", X.shape, "| cases:", int(y.sum()))
    return cohort


def label_lookup(category_labels: pd.DataFrame) -> dict:
    """{feature: {model_value: display_label}} using the first panel that has a label."""
    out: dict = {}
    if category_labels is None or category_labels.empty:
        return out
    tidy = category_labels.dropna(subset=["model_value"]).sort_values("panel")
    for row in tidy.itertuples(index=False):
        out.setdefault(row.feature, {}).setdefault(str(row.model_value), row.display_label)
    return out
