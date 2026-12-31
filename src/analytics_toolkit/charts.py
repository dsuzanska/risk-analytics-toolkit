"""Static charts for the PDF report (matplotlib, light mode, print-friendly)."""

from __future__ import annotations

from io import BytesIO

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

from . import monitoring  # noqa: E402

SERIES = ["#257de0", "#f47230"]  # categorical slots 1-2 (validated palette)
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e3e3e3"
STATUS = {"stable": "#008a17", "monitor": "#f2a600", "significant shift": "#ec4647"}


def _style(ax, title: str):
    ax.set_title(title, loc="left", fontsize=10, color=TEXT, fontweight="bold")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=8)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _png(fig) -> BytesIO:
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf


def hbar(labels, values, title: str, fmt: str = "{:.1%}", ref: float | None = None,
         ref_label: str = "average") -> BytesIO:
    labels, values = list(labels)[::-1], list(values)[::-1]
    fig, ax = plt.subplots(figsize=(6.4, 0.32 * len(labels) + 0.9))
    ax.barh(labels, values, color=SERIES[0], height=0.6)
    for y, v in enumerate(values):
        ax.text(v, y, " " + fmt.format(v), va="center", fontsize=7.5, color=TEXT)
    if ref is not None:
        ax.axvline(ref, color=TEXT_2, linewidth=1, linestyle="--")
        ax.text(ref, len(labels) - 0.4, f" {ref_label} {fmt.format(ref)}", fontsize=7.5, color=TEXT_2)
    ax.set_xlim(0, max(values + ([ref] if ref else [])) * 1.22)
    _style(ax, title)
    return _png(fig)


def roc_chart(models) -> BytesIO:
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    ax.plot([0, 1], [0, 1], color=GRID, linewidth=1)
    for color, m in zip(SERIES, models.values()):
        fpr, tpr, _ = roc_curve(m.y_test, m.scores)
        ax.plot(fpr, tpr, color=color, linewidth=2, label=f"{m.label} (Gini {m.gini:.3f})")
    ax.set_xlabel("False positive rate", fontsize=8, color=TEXT_2)
    ax.set_ylabel("True positive rate", fontsize=8, color=TEXT_2)
    ax.legend(fontsize=7.5, frameon=False, loc="lower right")
    _style(ax, "ROC curves on the test set")
    ax.grid(color=GRID, linewidth=0.6)
    return _png(fig)


def psi_chart(psi) -> BytesIO:
    psi = psi.dropna(subset=["psi"]).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.4, 0.3 * len(psi) + 1.0))
    ax.barh(psi["feature"], psi["psi"], color=[STATUS[s] for s in psi["status"]], height=0.6)
    for y, (v, s) in enumerate(zip(psi["psi"], psi["status"])):
        ax.text(v, y, f" {v:.3f} {s}", va="center", fontsize=7.5, color=TEXT)
    for x in (monitoring.STABLE, monitoring.MONITOR):
        ax.axvline(x, color=TEXT_2, linewidth=0.8, linestyle="--")
    ax.set_xlim(0, max(psi["psi"].max(), monitoring.MONITOR) * 1.45)
    _style(ax, "Population stability per feature (dashed: 0.10 and 0.25)")
    return _png(fig)


def grade_chart(bands, target_name: str = "default") -> BytesIO:
    """Observed vs predicted rate per rating grade (grouped bars, two series)."""
    import numpy as np

    x = np.arange(len(bands))
    w = 0.38
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    ax.bar(x - w / 2 - 0.01, bands["observed"], w, color=SERIES[0], label="Observed")
    ax.bar(x + w / 2 + 0.01, bands["predicted"], w, color=SERIES[1], label="Predicted")
    for xi, v in zip(x, bands["observed"]):
        ax.text(xi - w / 2, v, f"{v:.0%}", ha="center", va="bottom", fontsize=7, color=TEXT)
    ax.set_xticks(x, bands["grade"])
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")
    _style(ax, f"Observed vs predicted {target_name} rate per rating grade (A = lowest risk)")
    ax.grid(axis="x", visible=False)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    return _png(fig)
