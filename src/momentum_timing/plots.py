"""Figures for a single run (written as PNG files)."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from momentum_timing.backtest import STRATEGIES
from momentum_timing.metrics import drawdown

if TYPE_CHECKING:
    from momentum_timing.pipeline import RunResult

COLORS = {"always_on": "#4c4c4c", "pause": "#1f77b4", "flip": "#ff7f0e", "vol_scaled": "#2ca02c"}


def plot_performance(returns: pd.DataFrame, title: str) -> plt.Figure:
    """Cumulative wealth (log scale) and drawdowns of each strategy."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True, height_ratios=(2, 1))
    for s in STRATEGIES:
        ax1.plot((1 + returns[s]).cumprod(), label=s, color=COLORS[s], lw=1.4)
        ax2.plot(drawdown(returns[s]), color=COLORS[s], lw=1.0)
    ax1.set_yscale("log")
    ax1.set_ylabel("growth of 1 (log)")
    ax1.set_title(title)
    ax1.legend(frameon=False, ncol=4)
    ax1.grid(alpha=0.3)
    ax2.set_ylabel("drawdown")
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def plot_probabilities(res: pd.DataFrame, threshold: float) -> plt.Figure:
    """Predicted probability over time with realised momentum returns."""
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.bar(
        res.index,
        res["wml"],
        width=25,
        color=["#2ca02c" if x > 0 else "#d62728" for x in res["wml"]],
        alpha=0.5,
    )
    ax.set_ylabel("WML return")
    ax2 = ax.twinx()
    ax2.plot(res.index, res["prob"], color="black", lw=1)
    ax2.axhline(threshold, color="black", ls="--", lw=0.8)
    ax2.set_ylabel("P(WML > 0)")
    ax2.set_ylim(0, 1)
    ax.set_title("Out-of-sample forecasts vs realised momentum returns")
    fig.tight_layout()
    return fig


def plot_importance(importances: pd.DataFrame, top: int = 15) -> plt.Figure | None:
    """Average feature importance across refits."""
    if importances.empty:
        return None
    mean = importances.mean().sort_values().tail(top)
    fig, ax = plt.subplots(figsize=(7, 0.35 * len(mean) + 1))
    ax.barh(mean.index, mean.to_numpy(), color="#1f77b4")
    ax.set_title("Mean feature importance across refits")
    ax.grid(alpha=0.3, axis="x")
    fig.tight_layout()
    return fig


def save_all(result: RunResult, out: Path) -> None:
    """Write all figures for a run to ``out``."""
    c = result.config
    title = (
        f"{result.dataset.universe}: {c.strategy.lookback}m momentum, {c.model.name}, "
        f"{c.backtest.train_window}m {c.backtest.window_type} window"
    )
    figs = {
        "performance.png": plot_performance(result.returns, title),
        "probabilities.png": plot_probabilities(result.returns, c.backtest.threshold),
        "importance.png": plot_importance(result.importances),
    }
    for name, fig in figs.items():
        if fig is not None:
            fig.savefig(out / name, dpi=110)
            plt.close(fig)
