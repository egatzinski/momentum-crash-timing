"""Data layer: an asset universe (daily + monthly returns) and macro series."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from momentum_timing.config import DataConfig
from momentum_timing.data import compustat, fred, french

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Universe:
    """Simple returns of the assets that momentum is formed over.

    Attributes:
        name: human-readable description.
        daily: date x asset daily returns.
        monthly: month-end x asset monthly returns.
    """

    name: str
    daily: pd.DataFrame
    monthly: pd.DataFrame

    def __post_init__(self) -> None:
        if list(self.daily.columns) != list(self.monthly.columns):
            raise ValueError("daily and monthly panels must have the same assets")


def load_universe(cfg: DataConfig, refresh: bool = False) -> Universe:
    """Load the universe described by ``cfg``."""
    if cfg.source == "french":
        monthly = french.industry_returns(
            cfg.cache_dir, cfg.weighting, daily=False, refresh=refresh
        )
        daily = french.industry_returns(cfg.cache_dir, cfg.weighting, daily=True, refresh=refresh)
        name = f"Ken French 49 industries ({cfg.weighting.upper()})"
    else:
        assert cfg.compustat_path is not None  # checked by Config
        prices = compustat.load_index_prices(
            cfg.compustat_path, cfg.compustat_filters, cfg.min_names
        )
        daily, monthly = compustat.returns_from_prices(prices)
        filt = ", ".join(f"{k}={v}" for k, v in cfg.compustat_filters.items()) or "all"
        name = f"Compustat index prices, {Path(cfg.compustat_path).name} ({filt})"
    daily = clean_returns(daily, cfg.max_abs_log_return_daily, "daily")
    monthly = clean_returns(monthly, cfg.max_abs_log_return_monthly, "monthly")
    return Universe(name=name, daily=daily, monthly=monthly)


def clean_returns(
    returns: pd.DataFrame, max_abs_log: float | None, label: str = ""
) -> pd.DataFrame:
    """Set returns with ``|log(1 + r)| > max_abs_log`` (or ``r <= -1``) to NaN."""
    if max_abs_log is None:
        return returns
    with np.errstate(invalid="ignore", divide="ignore"):
        bad = (returns <= -1) | (np.abs(np.log1p(returns)) > max_abs_log)
    n = int(bad.sum().sum())
    if n:
        log.warning("removed %d %s returns beyond |log r| > %s", n, label, max_abs_log)
    return returns.mask(bad)


def load_macro(cfg: DataConfig, refresh: bool = False) -> dict[str, pd.Series]:
    """FRED macro series keyed by FRED id."""
    return fred.load_macro(cfg.cache_dir, refresh=refresh)


__all__ = ["Universe", "clean_returns", "load_macro", "load_universe"]
