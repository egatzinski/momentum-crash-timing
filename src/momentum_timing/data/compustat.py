"""Loader for a user-supplied Compustat daily index-price file (licensed; never committed).

Expected columns (Compustat Global / North America Index Prices, daily):
``tic`` (index ticker), ``datadate`` (date), ``prccd`` (close level), plus any columns
used in ``compustat_filters`` such as ``indextype`` or ``indexcat``.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import pandas as pd

REQUIRED = ("tic", "datadate", "prccd")


def load_index_prices(
    path: str | Path, filters: Mapping[str, str] | None = None, min_names: int = 10
) -> pd.DataFrame:
    """Return a wide daily price panel (date x ticker) from a Compustat parquet file.

    Rows with missing ticker/date/price are dropped, ``filters`` are applied as equality
    constraints, duplicate (ticker, date) rows keep the last value, and dates with fewer than
    ``min_names`` priced tickers are removed (as in the original research code).

    Raises:
        FileNotFoundError: the file does not exist.
        ValueError: required columns are missing.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Compustat file not found: {path}. This data is licensed and not distributed; "
            "export it from WRDS and point data.compustat_path at it."
        )
    filters = dict(filters or {})
    import pyarrow.parquet as pq

    available = set(pq.read_schema(path).names)
    missing = [c for c in (*REQUIRED, *filters) if c not in available]
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")
    df = pd.read_parquet(path, columns=list(dict.fromkeys([*REQUIRED, *filters])))
    for col, value in filters.items():
        df = df[df[col] == value]
    df = df.dropna(subset=list(REQUIRED))
    df = df.assign(datadate=pd.to_datetime(df["datadate"]), prccd=df["prccd"].astype("float64"))
    prices = (
        df.drop_duplicates(["tic", "datadate"], keep="last")
        .pivot(index="datadate", columns="tic", values="prccd")
        .sort_index()
    )
    prices = prices[prices.notna().sum(axis=1) >= min_names]
    prices.index.name = "date"
    prices.columns.name = None
    return prices


def returns_from_prices(prices: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Daily and calendar-month simple returns from a price panel.

    Non-positive prices are treated as missing. Monthly returns use month-end closes.
    """
    prices = prices.where(prices > 0)
    daily = prices.pct_change(fill_method=None)
    monthly = prices.resample("ME").last().pct_change(fill_method=None)
    return daily.iloc[1:], monthly.iloc[1:]
