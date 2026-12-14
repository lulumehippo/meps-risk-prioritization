"""One-person SHAP 'waterfall' with every number in the same place.

shap.plots.waterfall puts a value label inside a bar when the bar is wide and outside when it is
narrow, so labels jump around. Here each bar is drawn explicitly and its label always sits just to
the right of the bar, in the same font, with the same format, e.g. "+8.2 pp" or "+$1,914".

Reading the chart: start at the average prediction (bottom), add each feature's contribution
(red pushes the prediction up, blue pushes it down), and finish at this person's prediction (top).
"""
from __future__ import annotations

import textwrap
from pathlib import Path

import numpy as np

RED, BLUE = "#D6455D", "#2D7DBB"
INK, MUTED, GRID = "#16262A", "#5C6B6E", "#E3EDEC"


def fmt_contribution(value: float, units: str) -> str:
    if units == "probability":
        return f"{value * 100:+.1f} pp"
    if units == "dollars":
        return f"{'+' if value >= 0 else '-'}${abs(value):,.0f}"
    return f"{value:+.2f}"


def fmt_total(value: float, units: str) -> str:
    if units == "probability":
        return f"{value * 100:.1f}%"
    if units == "dollars":
        return f"${value:,.0f}"
    return f"{value:.2f}"


def plot_person_waterfall(values, base: float, prediction: float, names, shown, units: str, title: str,
                          path: Path, max_display: int = 11, subtitle: str | None = None,
                          prediction_label: str = "This person's prediction",
                          base_label: str = "Average prediction") -> dict:
    """values: SHAP values for one person; names/shown: display name and displayed value per feature."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker

    values = np.asarray(values, float)
    order = np.argsort(-np.abs(values))
    keep = order[:max_display]
    rest = order[max_display:]
    items = [(textwrap.fill(f"{names[j]} = {shown[j]}", 42), values[j]) for j in keep]
    if len(rest):
        items.append((f"{len(rest)} other features combined", float(values[rest].sum())))
    # bottom -> top in the order of importance reversed, so the biggest bar is at the top
    items = items[::-1]

    additive_gap = float(base + values.sum() - prediction)
    scale = 100.0 if units == "probability" else 1.0
    n = len(items)
    fig, ax = plt.subplots(figsize=(11.5, 0.5 * n + 1.8))
    cum = float(base)
    spans = []
    for k, (_, v) in enumerate(items):
        lo, hi = (cum, cum + v) if v >= 0 else (cum + v, cum)
        spans.append((lo, hi, v))
        ax.barh(k, (hi - lo) * scale, left=lo * scale, color=RED if v >= 0 else BLUE, height=0.62, zorder=3)
        cum += v
    xmax = max(max(s[1] for s in spans), base, prediction) * scale
    xmin = min(min(s[0] for s in spans), base, prediction) * scale
    pad = (xmax - xmin) * 0.02
    for k, (lo, hi, v) in enumerate(spans):                # label: always right of the bar
        ax.text(hi * scale + pad, k, fmt_contribution(v, units), va="center", ha="left",
                fontsize=11, fontweight="bold", color=RED if v >= 0 else BLUE, zorder=4)
    # connectors between consecutive bars
    run = float(base)
    for k, (_, v) in enumerate(items[:-1]):
        run += v
        ax.plot([run * scale, run * scale], [k + 0.31, k + 1 - 0.31], color="#9AA7A9", lw=0.8, zorder=2)
    ax.axvline(base * scale, color=MUTED, lw=1, ls="--", zorder=1)
    ax.axvline(prediction * scale, color=INK, lw=1, ls="--", zorder=1)
    ax.set_yticks(range(n))
    ax.set_yticklabels([t for t, _ in items], fontsize=10.5, color=INK)
    ax.text(base * scale, n - 0.05, f"{base_label}\n{fmt_total(base, units)}", ha="left", va="bottom",
            fontsize=10, color=MUTED)
    ax.text(prediction * scale, n - 0.05, f"{prediction_label}\n{fmt_total(prediction, units)}", ha="right",
            va="bottom", fontsize=11, fontweight="bold", color=INK)
    ax.set_ylim(-0.6, n + 0.9)
    right = xmax + (xmax - xmin) * 0.16
    ax.set_xlim(max(0, xmin - (xmax - xmin) * 0.06) if units != "log-odds" else xmin - pad, right)
    ax.set_xlabel("Predicted hospitalization risk (%)" if units == "probability"
                  else "Predicted next-year spending ($)" if units == "dollars" else "Model output")
    if units == "dollars":
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_title(title, loc="left", fontsize=14, fontweight="bold", color="#0B4048", pad=34)
    sub = subtitle or "Red bars push the prediction up, blue bars push it down."
    ax.text(0, 1.03, sub, transform=ax.transAxes, ha="left", fontsize=10, color=MUTED)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return {"additivity_gap": additive_gap, "shown_features": len(keep), "other_features": int(len(rest))}
