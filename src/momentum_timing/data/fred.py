"""FRED macro series via the public ``fredgraph.csv`` endpoint (no API key needed).

Source: Federal Reserve Bank of St. Louis, https://fred.stlouisfed.org. Some series carry
third-party copyright (e.g. Moody's for BAA10Y), so data is downloaded locally, never committed.
"""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd

from momentum_timing.data.download import cached_table

URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}"

# Series used as macro features. ``release_lag`` is the number of months after the
# observation month before the value is public, applied when aligning to month-ends.
SERIES: dict[str, dict[str, object]] = {
    "VIXCLS": {"name": "vix", "release_lag": 0},  # CBOE VIX, daily close
    "T10Y2Y": {"name": "term_spread", "release_lag": 0},  # 10y minus 2y Treasury, daily
    "BAA10Y": {"name": "credit_spread", "release_lag": 0},  # Moody's Baa minus 10y, daily
    "CPIAUCNS": {"name": "cpi", "release_lag": 1},  # CPI-U index, monthly, out mid next month
    # Philadelphia Fed manufacturing current general activity diffusion index; a free,
    # PMI-like survey published in the third week of the same month.
    "GACDFSA066MSFRBPHI": {"name": "philly_fed", "release_lag": 0},
}


def parse_fred_csv(text: str) -> pd.Series:
    """Parse a ``fredgraph.csv`` response into a float Series indexed by date."""
    df = pd.read_csv(io.StringIO(text))
    date_col, value_col = df.columns[0], df.columns[1]
    values = pd.to_numeric(df[value_col], errors="coerce")  # "." marks missing values
    index = pd.DatetimeIndex(pd.to_datetime(df[date_col]), name="date")
    series = pd.Series(values.to_numpy(), index=index, name=value_col).dropna()
    if series.empty:
        raise ValueError("no data rows found")
    return series


def load_series(series: str, cache_dir: str | Path, refresh: bool = False) -> pd.Series:
    """Download (or read from cache) one FRED series."""
    path = Path(cache_dir) / "fred" / f"{series}.csv"
    return cached_table(URL.format(series=series), path, parse_fred_csv, refresh=refresh)


def load_macro(cache_dir: str | Path, refresh: bool = False) -> dict[str, pd.Series]:
    """All macro series keyed by FRED id."""
    return {sid: load_series(sid, cache_dir, refresh=refresh) for sid in SERIES}
