"""Performance, classification and jackknife statistics for monthly return series.

Conventions: inputs are monthly *simple* returns of a zero-cost long-short portfolio, so
Sharpe and Sortino ratios do not subtract a risk-free rate. Annualised return is the
arithmetic mean x 12; drawdowns and CAGR use compounded wealth.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

PERIODS = 12


def sharpe(r: pd.Series) -> float:
    """Annualised Sharpe ratio (mean / std x sqrt(12))."""
    sd = r.std(ddof=1)
    return float(r.mean() / sd * np.sqrt(PERIODS)) if sd > 0 else float("nan")


def sortino(r: pd.Series) -> float:
    """Annualised Sortino ratio with a zero target: mean / sqrt(mean(min(r, 0)^2))."""
    downside = np.sqrt(np.mean(np.minimum(r.to_numpy(), 0.0) ** 2))
    return float(r.mean() / downside * np.sqrt(PERIODS)) if downside > 0 else float("nan")


def drawdown(r: pd.Series) -> pd.Series:
    """Drawdown of compounded wealth, as a non-positive fraction of the running peak."""
    wealth = (1 + r).cumprod()
    peak = np.maximum(wealth.cummax(), 1.0)
    return wealth / peak - 1


def max_drawdown(r: pd.Series) -> float:
    """Largest peak-to-trough loss of compounded wealth (positive number)."""
    return float(-drawdown(r).min()) if len(r) else 0.0


def cagr(r: pd.Series) -> float:
    """Compound annual growth rate."""
    if len(r) == 0:
        return float("nan")
    wealth = float((1 + r).prod())
    return wealth ** (PERIODS / len(r)) - 1 if wealth > 0 else -1.0


def perf_stats(r: pd.Series) -> dict[str, float]:
    """Headline statistics of one monthly return series."""
    r = r.dropna()
    mdd = max_drawdown(r)
    g = cagr(r)
    return {
        "ann_return": float(r.mean() * PERIODS),
        "cagr": g,
        "ann_vol": float(r.std(ddof=1) * np.sqrt(PERIODS)),
        "sharpe": sharpe(r),
        "sortino": sortino(r),
        "max_drawdown": mdd,
        "calmar": g / mdd if mdd > 0 else float("nan"),
        "worst_month": float(r.min()),
        "skew": float(r.skew()),
        "hit_rate": float((r > 0).mean()),
        "months": float(len(r)),
    }


def perf_table(returns: pd.DataFrame) -> pd.DataFrame:
    """Strategies (rows) x statistics (columns)."""
    return pd.DataFrame({c: perf_stats(returns[c]) for c in returns.columns}).T


def classification_stats(
    label: pd.Series, prob: pd.Series, threshold: float = 0.5
) -> dict[str, float]:
    """Out-of-sample quality of the probability forecasts."""
    y = label.to_numpy().astype(int)
    pred = (prob.to_numpy() >= threshold).astype(int)
    auc = roc_auc_score(y, prob) if len(np.unique(y)) == 2 else float("nan")
    return {
        "auc": float(auc),
        "accuracy": float((pred == y).mean()),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "base_rate": float(y.mean()),
        "share_invested": float(pred.mean()),
    }


def crash_avoidance(wml: pd.Series, signal: pd.Series, pct: float = 0.1) -> dict[str, float]:
    """How often the model was out of the market in the worst ``pct`` of momentum months."""
    cutoff = wml.quantile(pct)
    worst = wml <= cutoff
    return {
        "worst_months": float(worst.sum()),
        "paused_in_worst": float((signal[worst] == 0).mean()),
        "paused_overall": float((signal == 0).mean()),
    }


def jackknife(data: pd.DataFrame, stat: Callable[[pd.DataFrame], float]) -> dict[str, float]:
    """Delete-one jackknife estimate of bias and standard error of ``stat(data)``.

    ``bias = (T-1) * (mean(theta_-i) - theta)``, ``se = sqrt((T-1)/T * sum((theta_-i -
    mean)^2))``. Reliable for smooth statistics (means, Sharpe, Sortino). Treat values
    for drawdown-based statistics as indicative only.
    """
    t = len(data)
    full = stat(data)
    values = np.array([stat(data.drop(index=data.index[i])) for i in range(t)])
    mean = values.mean()
    se = np.sqrt((t - 1) / t * np.sum((values - mean) ** 2))
    bias = (t - 1) * (mean - full)
    return {
        "estimate": float(full),
        "bias": float(bias),
        "bias_corrected": float(full - bias),
        "std_error": float(se),
        "t_stat": float(full / se) if se > 0 else float("nan"),
    }


def jackknife_table(returns: pd.DataFrame, benchmark: str = "always_on") -> pd.DataFrame:
    """Jackknife the Sharpe and Sortino of every strategy, plus each Sharpe minus the benchmark's.

    The difference is the statistic that matters: does timing beat plain momentum on the
    same months?
    """
    rows = {}
    for col in returns.columns:
        rows[(col, "sharpe")] = jackknife(returns[[col]], lambda d, c=col: sharpe(d[c]))
        rows[(col, "sortino")] = jackknife(returns[[col]], lambda d, c=col: sortino(d[c]))
        if col != benchmark:
            pair = returns[[col, benchmark]]
            rows[(col, f"sharpe_minus_{benchmark}")] = jackknife(
                pair, lambda d, c=col: sharpe(d[c]) - sharpe(d[benchmark])
            )
    out = pd.DataFrame(rows).T
    out.index.names = ["strategy", "statistic"]
    return out
