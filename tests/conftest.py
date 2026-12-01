from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from momentum_timing.config import Config
from momentum_timing.data import Universe


def make_universe(
    n_assets: int = 20, start: str = "1995-01-01", end: str = "2008-12-31", seed: int = 0
) -> Universe:
    """Random daily returns with a weak persistent drift per asset; monthly by compounding."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(start, end, name="date")
    cols = [f"A{i:02d}" for i in range(n_assets)]
    drift = rng.normal(0, 0.0003, size=(len(days), n_assets)).cumsum(axis=0) * 0.01
    daily = pd.DataFrame(
        rng.normal(0.0003, 0.01, size=(len(days), n_assets)) + drift, index=days, columns=cols
    )
    monthly = (1 + daily).groupby(daily.index + pd.offsets.MonthEnd(0)).prod() - 1
    monthly.index.name = "date"
    return Universe(name="synthetic", daily=daily, monthly=monthly)


def make_macro(
    start: str = "1994-01-01", end: str = "2009-03-31", seed: int = 1
) -> dict[str, pd.Series]:
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(start, end)
    months = pd.date_range(start, end, freq="MS")

    def walk(idx, level, scale):
        return pd.Series(level + rng.normal(0, scale, len(idx)).cumsum(), index=idx)

    return {
        "VIXCLS": walk(days, 20, 0.5).clip(lower=9),
        "T10Y2Y": walk(days, 1.0, 0.02),
        "BAA10Y": walk(days, 2.0, 0.01),
        "CPIAUCNS": pd.Series(150 * 1.002 ** np.arange(len(months)), index=months),
        "GACDFSA066MSFRBPHI": walk(months, 5, 3),
    }


@pytest.fixture(scope="session")
def universe() -> Universe:
    return make_universe()


@pytest.fixture(scope="session")
def macro() -> dict[str, pd.Series]:
    return make_macro()


@pytest.fixture
def small_cfg() -> Config:
    return Config(name="test").with_overrides(
        data={"start": "1997-01", "min_names": 5},
        backtest={"train_window": 36, "retrain_every": 6},
        model={"name": "logit"},
    )
