"""The 'top-50 review list' checks, written so a non-statistician can read them.

Question answered: if a care team could only look at 50 people in the held-out test set, how many
of those 50 were really hospitalized the following year, and is that better than (a) a simpler
model and (b) picking 50 people at random?

Outputs (all plain-language column names; one idea per table):
  top50_review_test.csv        three lists side by side: the model, the small baseline, random picks
  top50_overlap_test.csv       who is on both lists, only the model's, only the baseline's
  top50_difference_ci_test.csv how big the 'model minus baseline' gap is and how uncertain it is
  top_k_sensitivity_test.csv   the same comparison for other list sizes (25, 50, 100, 135, 270)
  top50_review_test.png        one picture of the above

Nothing here refits a model. It needs only the held-out test predictions.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .utils import save_table

K_DEFAULT = 50
SENSITIVITY_K = (25, 50, 100, 135, 270)
N_BOOT = 2000
SEED = 606

TEAL, TEAL_DARK, TEAL_PALE = "#028090", "#0B4048", "#CFEDE9"
GREY, GREY_DARK = "#B8C4C6", "#5C6B6E"


def _top(p: np.ndarray, k: int) -> np.ndarray:
    return np.argsort(-np.asarray(p), kind="stable")[:k]


def _random_range(n: int, cases: int, k: int) -> tuple[float, int, int]:
    """Expected hospitalized among k people drawn at random, and a 95% range (hypergeometric)."""
    from scipy.stats import hypergeom
    dist = hypergeom(n, cases, k)
    return k * cases / n, int(dist.ppf(0.025)), int(dist.ppf(0.975))


def _household_index(groups) -> list[np.ndarray]:
    codes, uniques = pd.factorize(pd.Series(groups))
    order = np.argsort(codes, kind="stable")
    boundaries = np.flatnonzero(np.diff(codes[order])) + 1
    return np.split(order, boundaries)


def household_bootstrap_gap(y, p_model, p_base, groups, ks, n_boot=N_BOOT, seed=SEED) -> dict:
    """For each k: model-minus-baseline hospitalized counts in resampled test sets.

    Households are resampled as whole units (several adults can share a household), and the top-k
    lists are rebuilt inside every resample, so the interval reflects both who is picked and who
    is later hospitalized.
    """
    y, p_model, p_base = map(np.asarray, (y, p_model, p_base))
    blocks = _household_index(groups)
    rng = np.random.default_rng(seed)
    out = {k: np.empty(n_boot) for k in ks}
    for b in range(n_boot):
        pick = rng.integers(0, len(blocks), len(blocks))
        idx = np.concatenate([blocks[i] for i in pick])
        yb, pm, pb = y[idx], p_model[idx], p_base[idx]
        for k in ks:
            out[k][b] = yb[_top(pm, k)].sum() - yb[_top(pb, k)].sum()
    return out


def build_review_tables(y, p_model, p_base, groups, model_name: str, k: int = K_DEFAULT,
                        sensitivity_k=SENSITIVITY_K, n_boot: int = N_BOOT) -> dict[str, pd.DataFrame]:
    y = np.asarray(y).astype(int)
    p_model, p_base = np.asarray(p_model, float), np.asarray(p_base, float)
    n, cases = len(y), int(y.sum())
    k = min(k, n)
    prevalence = cases / n
    top_m, top_b = _top(p_model, k), _top(p_base, k)
    hits_m, hits_b = int(y[top_m].sum()), int(y[top_b].sum())
    exp_r, lo_r, hi_r = _random_range(n, cases, k)

    def row(name, hits, note):
        return {"Review list": name, "People reviewed": k,
                "Hospitalized next year (count)": round(float(hits), 1),
                "Hit rate (% of the list)": round(100 * hits / k, 1),
                f"Share of all {cases} hospitalized people found (%)": round(100 * hits / cases, 1),
                "Times better than random": round(hits / exp_r, 1),
                "How to read it": note}

    summary = pd.DataFrame([
        row(f"Model's top {k} ({model_name})", hits_m,
            f"{hits_m} of the {k} highest-ranked people were hospitalized the next year"),
        row(f"Simple baseline's top {k}", hits_b,
            f"{hits_b} of the {k} highest-ranked people by the simple 3-variable model (age, prior hospital stays, prior spending) were hospitalized"),
        row(f"{k} people picked at random (expected)", exp_r,
            f"No model: about {exp_r:.1f} would be hospitalized by chance (95% range {lo_r} to {hi_r}), "
            f"because {100 * prevalence:.1f}% of all test adults were")])

    both = np.intersect1d(top_m, top_b)
    only_m = np.setdiff1d(top_m, top_b)
    only_b = np.setdiff1d(top_b, top_m)

    def grp(name, idx, note):
        h = int(y[idx].sum())
        return {"Group": name, "People": len(idx), "Hospitalized next year": h,
                "Hit rate (% of the group)": round(100 * h / len(idx), 1) if len(idx) else np.nan,
                "How to read it": note}

    overlap = pd.DataFrame([
        grp("On both lists", both, "People both models agree are high risk"),
        grp("Only on the model's list", only_m, "People the model added that the baseline missed"),
        grp("Only on the baseline's list", only_b, "People the baseline picked that the model did not")])

    ks = sorted(set(sensitivity_k) | {k})
    gaps = household_bootstrap_gap(y, p_model, p_base, groups, ks, n_boot=n_boot)
    sens_rows = []
    for kk in ks:
        tm, tb = _top(p_model, kk), _top(p_base, kk)
        hm, hb = int(y[tm].sum()), int(y[tb].sum())
        lo, hi = np.percentile(gaps[kk], [2.5, 97.5])
        er = kk * prevalence
        sens_rows.append({
            "List size": kk, "Which share of the test set": f"top {100 * kk / n:.1f}%",
            "Model: hospitalized": hm, "Baseline: hospitalized": hb,
            "Random: hospitalized (expected)": round(er, 1),
            "Model minus baseline (people)": hm - hb,
            "95% interval low": round(float(lo), 1), "95% interval high": round(float(hi), 1),
            "Interval includes 0": bool(lo <= 0 <= hi)})
    sensitivity = pd.DataFrame(sens_rows)

    g = gaps[k]
    lo, hi = np.percentile(g, [2.5, 97.5])
    diff = pd.DataFrame([{
        "Comparison": f"Hospitalized people in the model's top {k} minus the baseline's top {k}",
        "Observed difference (people)": hits_m - hits_b,
        "95% interval low": round(float(lo), 1), "95% interval high": round(float(hi), 1),
        "Share of resamples where the model is ahead (%)": round(100 * float((g > 0).mean()), 1),
        "Share where the two lists tie (%)": round(100 * float((g == 0).mean()), 1),
        "Resamples": n_boot,
        "How to read it": ("The interval includes 0, so with one test set we cannot say the model's list is "
                           "really better than the baseline's; the gap could be luck."
                           if lo <= 0 <= hi else
                           "The interval stays above 0: the model's list found more hospitalized people "
                           "than the baseline's in this test set.")}])
    return {"summary": summary, "overlap": overlap, "difference": diff, "sensitivity": sensitivity,
            "facts": {"k": k, "n": n, "cases": cases, "prevalence": prevalence, "hits_model": hits_m,
                      "hits_base": hits_b, "random_expected": exp_r, "random_low": lo_r, "random_high": hi_r,
                      "gap_low": float(lo), "gap_high": float(hi), "model_name": model_name,
                      "overlap_people": int(len(both)), "overlap_hits": int(y[both].sum()),
                      "model_only_people": int(len(only_m)), "model_only_hits": int(y[only_m].sum()),
                      "base_only_people": int(len(only_b)), "base_only_hits": int(y[only_b].sum())}}


def plot_review(tables: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    f = tables["facts"]
    k = f["k"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.5, 5.2), gridspec_kw={"width_ratios": [1.15, 1.0], "wspace": 0.5})
    fig.suptitle(f"If a care team could review only {k} people, how many were really hospitalized next year?",
                 fontsize=14, fontweight="bold", color=TEAL_DARK, y=1.0)

    names = [f"Model's\ntop {k}", f"Simple baseline's\ntop {k}", f"Random\n{k} people\n(expected)"]
    vals = [f["hits_model"], f["hits_base"], f["random_expected"]]
    cols = [TEAL, GREY_DARK, GREY]
    bars = a.bar(names, vals, color=cols, width=0.62)
    yerr = [[f["random_expected"] - f["random_low"]], [f["random_high"] - f["random_expected"]]]
    a.errorbar([2], [f["random_expected"]], yerr=yerr, color="#33454A", capsize=5, lw=1.4)
    for i, v in enumerate(vals):
        top = f["random_high"] if i == 2 else v
        label = f"{v:.1f}" if i == 2 else f"{int(v)}"
        a.text(i, top + 0.7, f"{label}\n({100 * v / k:.0f}% of {k})", ha="center", va="bottom", fontsize=11,
               fontweight="bold", color="#16262A")
    a.set_ylim(0, max(vals + [f["random_high"]]) * 1.35)
    a.set_ylabel("People hospitalized next year")
    a.set_title("Hospitalized people found in each list of 50", fontsize=11.5, loc="left", color="#16262A")

    groups = [("On both lists", f["overlap_people"], f["overlap_hits"]),
              ("Only on the model's list", f["model_only_people"], f["model_only_hits"]),
              ("Only on the baseline's list", f["base_only_people"], f["base_only_hits"])]
    ypos = np.arange(len(groups))[::-1]
    for yy, (name, people, hits) in zip(ypos, groups):
        b.barh(yy, hits, color=TEAL, height=0.55)
        b.barh(yy, people - hits, left=hits, color=TEAL_PALE, height=0.55)
        b.text(hits / 2, yy, f"{hits}", ha="center", va="center", color="white", fontsize=11, fontweight="bold")
        b.text(hits + (people - hits) / 2, yy, f"{people - hits}", ha="center", va="center",
               color=TEAL_DARK, fontsize=11)
        share = f"{100 * hits / people:.0f}% hospitalized" if people else "nobody on this list"
        b.text(people + 0.8, yy, f"{people} people  ·  {share}",
               va="center", fontsize=10, color="#16262A")
    b.set_yticks(ypos)
    b.set_yticklabels([g[0] for g in groups], fontsize=10.5)
    b.set_xlim(0, 52)
    b.set_xlabel("People on the list (dark = hospitalized next year, light = not)")
    b.set_title("Who is on which list", fontsize=11.5, loc="left", color="#16262A")
    for ax in (a, b):
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    notes = ["Simple baseline = logistic model using only age, prior hospital stays and prior spending.",
             f"Whisker on the random bar: 95% range for {k} random picks ({f['random_low']} to {f['random_high']}). "
             f"Overall, {100 * f['prevalence']:.1f}% of the {f['n']:,} test adults ({f['cases']} people) were hospitalized.",
             f"Model minus baseline: {f['hits_model'] - f['hits_base']:+d} people "
             f"(95% household-bootstrap interval {f['gap_low']:+.0f} to {f['gap_high']:+.0f}). "
             + ("The interval includes 0, so this is a suggestive, not a proven, advantage. "
                if f["gap_low"] <= 0 <= f["gap_high"] else "")
             + "Held-out test set; one retrospective evaluation."]
    for i, line in enumerate(notes):
        fig.text(0.06, -0.05 - 0.055 * i, line, fontsize=10, color=GREY_DARK if i < 2 else "#16262A", ha="left")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def write_review_outputs(tables: dict, tables_dir: Path, figures_dir: Path, extra_dirs=()) -> list[Path]:
    """Write the CSVs (and copy them to extra_dirs) and the figure."""
    names = {"summary": "top50_review_test.csv", "overlap": "top50_overlap_test.csv",
             "difference": "top50_difference_ci_test.csv", "sensitivity": "top_k_sensitivity_test.csv"}
    written = []
    for key, name in names.items():
        written.append(save_table(tables[key], tables_dir / name))
        for d in extra_dirs:
            written.append(save_table(tables[key], Path(d) / name))
    fig_path = figures_dir / "top50_review_test.png"
    plot_review(tables, fig_path)
    written.append(fig_path)
    return written
