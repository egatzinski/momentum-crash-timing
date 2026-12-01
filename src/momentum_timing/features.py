"""Feature matrix for the meta-model.

Row *t* (a month-end) may only use information available at the close of *t*; it is used to
predict the momentum return of month *t+1*. Macro series that are published with a delay are
shifted by their release lag (e.g. CPI for month *m* is published in month *m+1*).

Feature groups:
    macro: VIX level and 1m change, 10y-2y slope, Baa-10y credit spread and its 1m change,
        CPI year-on-year inflation, Philadelphia Fed manufacturing index.
    cross_section: cross-sectional dispersion, skewness and kurtosis of the month's asset
        returns; average pairwise correlation of daily returns over the last 63 days;
        winner-minus-loser spread of the ranking signal; breadth (share of assets up over 12m).
    momentum: WML return over 1m and 12m, and WML realised volatility over 126 days
        (Barroso & Santa-Clara, 2015).
    market: universe equal-weight return over 1m and 24m, a bear-market flag (24m return
        < 0; Daniel & Moskowitz, 2016), and 1m realised market volatility.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import numpy as np
import pandas as pd

from momentum_timing.data.fred import SERIES

TRADING_DAYS = 252


def _month_end_last(series: pd.Series) -> pd.Series:
    """Last observation within each calendar month, indexed by month-end."""
    return series.resample("ME").last()


def macro_features(macro: Mapping[str, pd.Series]) -> pd.DataFrame:
    """Month-end macro features with publication lags applied."""
    cols: dict[str, pd.Series] = {}
    aligned: dict[str, pd.Series] = {}
    for sid, raw in macro.items():
        meta = SERIES.get(sid, {"name": sid, "release_lag": 0})
        s = _month_end_last(raw).ffill(limit=2)
        aligned[str(meta["name"])] = s.shift(int(meta["release_lag"]))
    if "vix" in aligned:
        cols["vix"] = aligned["vix"]
        cols["vix_chg_1m"] = aligned["vix"].diff()
    if "term_spread" in aligned:
        cols["term_spread"] = aligned["term_spread"]
    if "credit_spread" in aligned:
        cols["credit_spread"] = aligned["credit_spread"]
        cols["credit_chg_1m"] = aligned["credit_spread"].diff()
    if "cpi" in aligned:
        cols["cpi_yoy"] = aligned["cpi"].pct_change(12, fill_method=None)
    if "philly_fed" in aligned:
        cols["philly_fed"] = aligned["philly_fed"]
    return pd.DataFrame(cols)


def avg_pairwise_corr(daily: pd.DataFrame, window: int = 63, min_obs: int = 40) -> pd.Series:
    """Average pairwise correlation of daily returns over the trailing ``window`` days.

    Sampled at each month-end; assets with fewer than ``min_obs`` returns are excluded.
    """
    out = {}
    month_ends = daily.groupby(daily.index + pd.offsets.MonthEnd(0)).tail(1).index
    for day in month_ends:
        block = daily.loc[:day].tail(window)
        block = block.loc[:, block.count() >= min_obs]
        if block.shape[1] < 3:
            continue
        c = block.corr().to_numpy()
        iu = np.triu_indices_from(c, k=1)
        out[day + pd.offsets.MonthEnd(0)] = np.nanmean(c[iu])
    return pd.Series(out, name="xs_corr_63d", dtype=float)


def cross_section_features(
    monthly: pd.DataFrame, daily: pd.DataFrame, signal: pd.DataFrame, quantile: float
) -> pd.DataFrame:
    """Cross-sectional state of the universe at each month-end."""
    hi = signal.quantile(1 - quantile, axis=1)
    lo = signal.quantile(quantile, axis=1)
    winners = signal.where(signal.ge(hi, axis=0)).mean(axis=1)
    losers = signal.where(signal.le(lo, axis=0)).mean(axis=1)
    ret_12m = np.expm1(np.log1p(monthly).rolling(12, min_periods=12).sum())
    breadth = (ret_12m > 0).astype(float).where(ret_12m.notna()).mean(axis=1)
    return pd.DataFrame(
        {
            "xs_disp": monthly.std(axis=1),
            "xs_skew": monthly.skew(axis=1),
            "xs_kurt": monthly.kurt(axis=1),
            "xs_corr_63d": avg_pairwise_corr(daily),
            "signal_spread": winners - losers,
            "breadth_12m": breadth,
        }
    )


def momentum_features(wml_monthly: pd.Series, wml_daily: pd.Series) -> pd.DataFrame:
    """Recent performance and risk of the momentum portfolio itself."""
    vol = wml_daily.rolling(126, min_periods=100).std() * np.sqrt(TRADING_DAYS)
    return pd.DataFrame(
        {
            "wml_ret_1m": wml_monthly,
            "wml_ret_12m": np.expm1(np.log1p(wml_monthly).rolling(12, min_periods=12).sum()),
            "wml_vol_126d": _month_end_last(vol),
        }
    )


def market_features(monthly: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    """Universe-level (equal-weight) market state."""
    mkt_m = monthly.mean(axis=1)
    mkt_d = daily.mean(axis=1)
    ret_24m = np.expm1(np.log1p(mkt_m).rolling(24, min_periods=24).sum())
    vol_1m = mkt_d.groupby(mkt_d.index + pd.offsets.MonthEnd(0)).std() * np.sqrt(TRADING_DAYS)
    return pd.DataFrame(
        {
            "mkt_ret_1m": mkt_m,
            "mkt_ret_24m": ret_24m,
            "bear_market": (ret_24m < 0).astype(float).where(ret_24m.notna()),
            "mkt_vol_1m": vol_1m,
        }
    )


def build_features(
    monthly: pd.DataFrame,
    daily: pd.DataFrame,
    signal: pd.DataFrame,
    wml_monthly: pd.Series,
    wml_daily: pd.Series,
    macro: Mapping[str, pd.Series] | None,
    groups: Iterable[str],
    quantile: float = 0.3,
) -> pd.DataFrame:
    """Assemble the requested feature groups into one month-end-indexed frame."""
    groups = set(groups)
    parts = []
    if "macro" in groups:
        if not macro:
            raise ValueError("macro feature group requested but no macro data supplied")
        parts.append(macro_features(macro))
    if "cross_section" in groups:
        parts.append(cross_section_features(monthly, daily, signal, quantile))
    if "momentum" in groups:
        parts.append(momentum_features(wml_monthly, wml_daily))
    if "market" in groups:
        parts.append(market_features(monthly, daily))
    features = pd.concat(parts, axis=1).sort_index().astype(float)
    features.index.name = "date"
    return features
