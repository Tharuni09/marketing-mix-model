"""Charts: sales decomposition, response curves, and the calibration result."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from .model import MMM
from .optimize import weekly_response

PALETTE = {"base": "#d0d7de", "search": "#2f6fdb", "social": "#8250df", "youtube": "#cf222e",
           "streaming_tv": "#bf8700", "retail_media": "#1a7f37"}
INK, MUTED, GRID = "#1f2328", "#6e7781", "#eaeef2"
LABELS = {"search": "Search", "social": "Social", "youtube": "YouTube",
          "streaming_tv": "Streaming TV", "retail_media": "Retail Media", "base": "Base"}


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#d0d7de")
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def _save(fig, path):
    if os.path.dirname(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")


def decomposition_chart(model: MMM, path: str) -> None:
    plt = _plt()
    c = model.contributions()
    dates = pd.to_datetime(c[model.date_col])
    fig, ax = plt.subplots(figsize=(11, 4.2))
    layers = ["base"] + model.channels
    ax.set_axisbelow(True)
    ax.stackplot(dates, *[c[l].clip(lower=0) for l in layers],
                 colors=[PALETTE.get(l, "#999") for l in layers],
                 labels=[LABELS.get(l, l) for l in layers], alpha=0.95, lw=0)
    ax.plot(dates, model._df[model.target], color=INK, lw=1, label="Actual sales")
    ax.set_title("Weekly sales, broken down by what drove them", loc="left", color=INK, fontsize=12)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"${v / 1000:,.0f}K"))
    ax.legend(ncol=7, frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0, -0.08))
    _style(ax)
    fig.tight_layout()
    _save(fig, path)
    plt.close(fig)


def response_curves_chart(model: MMM, current_weekly: dict[str, float], path: str) -> None:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for ch in model.channels:
        cur = current_weekly[ch]
        x = np.linspace(0, cur * 2.5, 200)
        y = weekly_response(model, ch, x)
        col = PALETTE.get(ch, "#999")
        ax.plot(x, y, color=col, lw=2, label=LABELS.get(ch, ch))
        ax.scatter([cur], [weekly_response(model, ch, cur)], color=col, s=28, zorder=3)
    ax.set_title("Response curves — weekly sales vs. weekly spend (dot = today)", loc="left",
                 color=INK, fontsize=12)
    ax.set_xlabel("Weekly spend", color=MUTED, fontsize=9)
    ax.set_ylabel("Weekly sales driven", color=MUTED, fontsize=9)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"${v / 1000:,.0f}K"))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"${v / 1000:,.0f}K"))
    ax.legend(frameon=False, fontsize=8)
    _style(ax)
    fig.tight_layout()
    _save(fig, path)
    plt.close(fig)


def calibration_chart(results: pd.DataFrame, path: str) -> None:
    """results: index = scenario label, columns = all_channels, untested_channels (errors 0-1)."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    x = np.arange(len(results))
    w = 0.36
    b1 = ax.bar(x - w / 2, results["all_channels"] * 100, w, color="#2f6fdb", label="All channels")
    b2 = ax.bar(x + w / 2, results["untested_channels"] * 100, w, color="#9ec2f7", label="Channels NOT lift-tested")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1, f"{b.get_height():.0f}%",
                    ha="center", fontsize=8, color=INK)
    ax.set_xticks(x, results.index, fontsize=9, color=INK)
    ax.set_ylabel("ROAS error vs. truth", color=MUTED, fontsize=9)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.set_title("Lift-test calibration makes channel ROAS trustworthy", loc="left", color=INK, fontsize=12)
    ax.legend(frameon=False, fontsize=8)
    _style(ax)
    fig.tight_layout()
    _save(fig, path)
    plt.close(fig)
