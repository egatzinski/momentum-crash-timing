"""Prediction targets, aligned so that row *t* describes month *t+1*."""

from __future__ import annotations

import pandas as pd


def forward_returns(wml_monthly: pd.Series) -> pd.Series:
    """Momentum return of month *t+1*, indexed by decision month *t*.

    The index is shifted onto the decision month, so ``fwd.loc[t]`` is the return earned by
    a position decided at the close of *t*. The last month has no forward return (NaN).
    """
    idx = wml_monthly.index
    fwd = wml_monthly.shift(-1)
    # Guard against gaps: only keep t whose next row is exactly the next calendar month.
    next_month = pd.Series(idx, index=idx).shift(-1)
    contiguous = next_month == (idx + pd.offsets.MonthEnd(1))
    return fwd.where(contiguous).rename("fwd_wml")


def make_labels(fwd: pd.Series) -> pd.Series:
    """Binary label: 1 if next month's momentum return is positive, 0 otherwise (NaN kept)."""
    return (fwd > 0).astype(float).where(fwd.notna()).rename("label")
