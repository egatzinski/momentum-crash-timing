"""Sanity checks that are reported in the README.

* :func:`umd_check` - does our industry momentum portfolio behave like the standard
  Fama-French stock momentum factor (UMD)?
* :func:`leakage_demo` - how much does the timing look-ahead in the original research code
  (features observed at the *end* of the month being predicted) inflate the results?
"""

from __future__ import annotations

from collections.abc import Mapping

import pandas as pd

from momentum_timing.config import Config
from momentum_timing.data import Universe, french
from momentum_timing.pipeline import Dataset, build_dataset, evaluate

# Feature types the original notebooks used (macro, cross-sectional moments and the
# cross-sectional mean return). The momentum group is excluded: shifting the portfolio's
# own return forward would hand the model its label, which the original code did not do.
ORIGINAL_GROUPS = ("macro", "cross_section", "market")


def umd_check(
    wml_monthly: pd.Series, cache_dir: str, start: str | None = None, refresh: bool = False
) -> dict[str, float]:
    """Correlation and annualised mean/vol of our WML versus Fama-French UMD."""
    umd = french.momentum_factor(cache_dir, refresh=refresh)
    both = pd.concat([wml_monthly.rename("wml"), umd], axis=1, sort=True).dropna()
    if start:
        both = both.loc[pd.Timestamp(start) + pd.offsets.MonthEnd(0) :]
    return {
        "months": float(len(both)),
        "correlation": float(both["wml"].corr(both["UMD"])),
        "wml_mean_ann": float(both["wml"].mean() * 12),
        "umd_mean_ann": float(both["UMD"].mean() * 12),
        "wml_vol_ann": float(both["wml"].std() * 12**0.5),
        "umd_vol_ann": float(both["UMD"].std() * 12**0.5),
    }


def leaky_dataset(ds: Dataset) -> Dataset:
    """Re-align features the way the original notebooks did (demonstration only).

    The row that predicts month *t+1* uses features measured at the end of *t+1*.
    """
    X = ds.X.shift(-1).dropna()
    return Dataset(
        X=X,
        y=ds.y.loc[X.index],
        fwd=ds.fwd.loc[X.index],
        wml_monthly=ds.wml_monthly,
        wml_vol=ds.wml_vol.loc[X.index],
        universe=ds.universe + " [LEAKY alignment]",
    )


def leakage_demo(
    cfg: Config, universe: Universe, macro: Mapping[str, pd.Series] | None
) -> pd.DataFrame:
    """Compare correct and leaky alignment on the same out-of-sample months.

    Uses the original notebooks' feature types (see ``ORIGINAL_GROUPS``).
    """
    cfg = cfg.with_overrides(model={"feature_groups": ORIGINAL_GROUPS})
    ds = build_dataset(cfg, universe, macro)
    oos_start = ds.X.index[cfg.backtest.train_window + 1].strftime("%Y-%m")
    cfg = cfg.with_overrides(backtest={"oos_start": oos_start})
    rows = {}
    for label, data in (
        ("correct (t predicts t+1)", ds),
        ("leaky (t+1 predicts t+1)", leaky_dataset(ds)),
    ):
        r = evaluate(cfg, data)
        rows[label] = {
            "auc": r.classification["auc"],
            "sharpe_always_on": r.performance.loc["always_on", "sharpe"],
            "sharpe_pause": r.performance.loc["pause", "sharpe"],
            "sharpe_flip": r.performance.loc["flip", "sharpe"],
            "mdd_pause": r.performance.loc["pause", "max_drawdown"],
            "oos_months": float(len(r.returns)),
        }
    return pd.DataFrame(rows).T
