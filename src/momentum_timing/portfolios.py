"""Cross-sectional momentum (winners-minus-losers) portfolio construction.

Timing convention used throughout the package: a quantity indexed by month-end *t* uses
information available at the close of *t* only. Weights formed at *t* earn the returns of
month *t+1*.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def momentum_signal(monthly: pd.DataFrame, lookback: int, skip: int = 1) -> pd.DataFrame:
    """Cumulative return over months ``t-lookback+1 .. t-skip``, indexed by formation month *t*.

    With ``lookback=12, skip=1`` and holding month *t+1*, this is the standard "12-2" signal
    (months -12 to -2 relative to the holding month). The most recent ``skip`` months are
    excluded to sidestep short-term reversal. Requires a complete window.
    """
    if lookback <= skip:
        raise ValueError("lookback must exceed skip")
    window = lookback - skip
    log_ret = np.log1p(monthly)
    cum = log_ret.rolling(window, min_periods=window).sum().shift(skip)
    return np.expm1(cum)


def wml_weights(signal: pd.DataFrame, quantile: float = 0.3, min_names: int = 10) -> pd.DataFrame:
    """Equal-weight long top-``quantile`` / short bottom-``quantile`` weights at each month-end.

    Each leg sums to +1 / -1, so the portfolio is dollar neutral with gross exposure 2.
    Months with fewer than ``min_names`` ranked assets get zero weights.
    """
    ranks = signal.rank(axis=1, pct=True)
    n = signal.notna().sum(axis=1)
    long = (ranks > 1 - quantile).astype(float)
    short = (ranks <= quantile).astype(float)
    long = long.div(long.sum(axis=1).replace(0, np.nan), axis=0)
    short = short.div(short.sum(axis=1).replace(0, np.nan), axis=0)
    weights = (long - short).fillna(0.0)
    weights[n < min_names] = 0.0
    return weights


def portfolio_returns(
    weights: pd.DataFrame, monthly: pd.DataFrame, daily: pd.DataFrame
) -> tuple[pd.Series, pd.Series]:
    """Monthly and daily returns of portfolios whose weights are set at each month-end.

    Weights at month-end *t* are applied to the monthly return of *t+1* (buy-and-hold over
    the month). The daily series applies the same weights to each day of *t+1*, a
    constant-weight approximation used only for volatility estimates. An asset whose return
    is missing in
    the holding period contributes zero (treated as cash), which avoids conditioning on
    survival through the month.

    Returns:
        ``(monthly, daily)`` Series. The monthly series is indexed by holding month-end.
    """
    held = weights.shift(1)  # weights formed at t apply to month t+1
    common = held.index.intersection(monthly.index)
    m = (held.loc[common] * monthly.loc[common].fillna(0.0)).sum(axis=1)
    active = held.loc[common].abs().sum(axis=1) > 0
    m = m[active]

    month_end = daily.index + pd.offsets.MonthEnd(0)
    daily_w = held.reindex(month_end).set_axis(daily.index)
    d = (daily_w * daily.fillna(0.0)).sum(axis=1)
    d = d[daily_w.abs().sum(axis=1) > 0]
    return m.rename("wml"), d.rename("wml")


def momentum_portfolio(
    monthly: pd.DataFrame,
    daily: pd.DataFrame,
    lookback: int,
    skip: int = 1,
    quantile: float = 0.3,
    min_names: int = 10,
) -> tuple[pd.Series, pd.Series, pd.DataFrame]:
    """Build the winners-minus-losers portfolio.

    Returns:
        ``(wml_monthly, wml_daily, signal)``.
    """
    signal = momentum_signal(monthly, lookback, skip)
    weights = wml_weights(signal, quantile, min_names)
    wml_m, wml_d = portfolio_returns(weights, monthly, daily)
    return wml_m, wml_d, signal
