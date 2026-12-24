"""Ken French Data Library loaders (free, research use).

Source: https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html
Files are downloaded on first use and cached; they are never committed to the repository.
"""

from __future__ import annotations

from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from momentum_timing.data.download import cached_table

BASE_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"

FILES = {
    "industries_monthly": "49_Industry_Portfolios_CSV.zip",
    "industries_daily": "49_Industry_Portfolios_daily_CSV.zip",
    "momentum_monthly": "F-F_Momentum_Factor_CSV.zip",
    "factors_monthly": "F-F_Research_Data_Factors_CSV.zip",
}


def parse_french_csv(text: str, block: int = 0) -> pd.DataFrame:
    """Parse one table from a Ken French CSV file.

    Files contain several tables (e.g. value-weighted then equal-weighted returns), each
    starting with a header line that begins with a comma. Returns are converted from
    percent to decimals and the missing-value markers (-99.99, -999) become NaN.
    Monthly tables (``YYYYMM``) are indexed by month-end, daily tables (``YYYYMMDD``) by day.

    Args:
        text: file contents.
        block: which table to return (0 = first).
    """
    lines = text.splitlines()
    headers = [i for i, line in enumerate(lines) if line.startswith(",")]
    if block >= len(headers):
        raise ValueError(f"file has {len(headers)} tables, block {block} requested")
    start = headers[block]
    columns = [c.strip() for c in lines[start].split(",")[1:]]
    dates, rows = [], []
    for line in lines[start + 1 :]:
        parts = [p.strip() for p in line.split(",")]
        if not parts[0].isdigit() or len(parts[0]) not in (6, 8):
            break
        dates.append(parts[0])
        rows.append([float(x) for x in parts[1 : len(columns) + 1]])
    if not rows:
        raise ValueError("no data rows found")
    values = np.array(rows)
    values[values <= -99.99] = np.nan
    if len(dates[0]) == 6:
        index = pd.to_datetime(dates, format="%Y%m") + pd.offsets.MonthEnd(0)
    else:
        index = pd.to_datetime(dates, format="%Y%m%d")
    df = pd.DataFrame(values / 100.0, index=pd.DatetimeIndex(index, name="date"), columns=columns)
    return df


def _load(key: str, cache_dir: str | Path, block: int = 0, refresh: bool = False) -> pd.DataFrame:
    fname = FILES[key]
    path = Path(cache_dir) / "french" / fname.replace("_CSV.zip", ".csv")
    parse = partial(parse_french_csv, block=block)
    return cached_table(BASE_URL + fname, path, parse, refresh=refresh, unzip=True)


def industry_returns(
    cache_dir: str | Path, weighting: str = "vw", daily: bool = False, refresh: bool = False
) -> pd.DataFrame:
    """49 industry portfolio returns (decimal), value- (block 0) or equal-weighted (block 1)."""
    if weighting not in ("vw", "ew"):
        raise ValueError("weighting must be 'vw' or 'ew'")
    key = "industries_daily" if daily else "industries_monthly"
    return _load(key, cache_dir, block=0 if weighting == "vw" else 1, refresh=refresh)


def momentum_factor(cache_dir: str | Path, refresh: bool = False) -> pd.Series:
    """Fama-French UMD ("Mom") factor, monthly, decimal."""
    return _load("momentum_monthly", cache_dir, refresh=refresh)["Mom"].rename("UMD")


def market_factors(cache_dir: str | Path, refresh: bool = False) -> pd.DataFrame:
    """Monthly Mkt-RF, SMB, HML, RF (decimal)."""
    return _load("factors_monthly", cache_dir, refresh=refresh)
