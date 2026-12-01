"""Walk-forward backtest of the momentum-timing meta-model.

At each decision month *t* the model is trained only on rows *s < t*. Row *s* carries the
label for month *s+1*, which is known by the close of *t* when *s+1 <= t*. It then predicts
P(momentum return in *t+1* > 0) from row *t*. Strategies compared:

* ``always_on``: plain momentum (WML) every month.
* ``pause``: hold WML when the model is confident (p >= threshold), otherwise cash.
* ``flip``: hold WML when confident, otherwise short it.
* ``vol_scaled``: no model; scale WML to a target volatility using its trailing 126-day
  realised volatility (Barroso & Santa-Clara, 2015). A strong simple benchmark.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from momentum_timing.config import BacktestConfig, ModelConfig
from momentum_timing.model import feature_importance, fit_model

STRATEGIES = ("always_on", "pause", "flip", "vol_scaled")


def walk_forward(
    X: pd.DataFrame,
    y: pd.Series,
    fwd: pd.Series,
    wml_vol: pd.Series,
    model_cfg: ModelConfig,
    bt: BacktestConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the walk-forward loop.

    Args:
        X: features indexed by decision month (no NaNs).
        y: labels aligned to ``X`` (label of month *t+1* at row *t*).
        fwd: realised momentum return of month *t+1* at row *t*.
        wml_vol: annualised trailing WML volatility at each decision month.
        model_cfg: classifier settings.
        bt: walk-forward settings.

    Returns:
        ``(results, importances)``. ``results`` is indexed by **holding** month (t+1), with
        decision date, probability, signal, the realised WML return and each strategy's
        return. ``importances`` has one row per refit.
    """
    if not X.index.equals(y.index) or not X.index.equals(fwd.index):
        raise ValueError("X, y and fwd must share the same index")
    if X.isna().any().any():
        raise ValueError("X contains NaNs; drop or impute before the backtest")
    n = len(X)
    first = bt.train_window
    if bt.oos_start is not None:
        start_date = pd.Timestamp(bt.oos_start) + pd.offsets.MonthEnd(0)
        first = max(first, int(np.searchsorted(X.index, start_date)))
    if first >= n:
        raise ValueError("not enough data for the requested training window / oos_start")

    rows, importances = [], []
    model = None
    for k, i in enumerate(range(first, n)):
        if model is None or k % bt.retrain_every == 0:
            lo = 0 if bt.window_type == "expanding" else max(0, i - bt.train_window)
            model = fit_model(model_cfg, X.iloc[lo:i], y.iloc[lo:i])
            imp = feature_importance(model, list(X.columns))
            if imp is not None:
                importances.append(pd.Series(imp, name=X.index[i]))
        p = float(model.predict_proba(X.iloc[[i]])[0, 1])
        rows.append({"decision_date": X.index[i], "prob": p})

    res = pd.DataFrame(rows).set_index("decision_date")
    res["signal"] = (res["prob"] >= bt.threshold).astype(int)
    res["label"] = y.loc[res.index]
    res["wml"] = fwd.loc[res.index]
    lev = (bt.target_vol / wml_vol.reindex(res.index)).clip(upper=bt.max_leverage).fillna(1.0)
    res["leverage_vol_scaled"] = lev
    res["always_on"] = res["wml"]
    res["pause"] = res["signal"] * res["wml"]
    res["flip"] = (2 * res["signal"] - 1) * res["wml"]
    res["vol_scaled"] = lev * res["wml"]
    res.index = res.index + pd.offsets.MonthEnd(1)
    res.index.name = "date"
    imp_df = pd.DataFrame(importances)
    return res, imp_df
