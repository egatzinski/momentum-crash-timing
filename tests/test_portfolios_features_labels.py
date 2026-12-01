from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from conftest import make_macro, make_universe
from momentum_timing.config import FEATURE_GROUPS
from momentum_timing.features import build_features, macro_features
from momentum_timing.labels import forward_returns, make_labels
from momentum_timing.portfolios import (
    momentum_portfolio,
    momentum_signal,
    portfolio_returns,
    wml_weights,
)

MONTHS = pd.date_range("2000-01-31", periods=6, freq="ME")


def test_momentum_signal_window_and_skip():
    r = pd.DataFrame({"a": [0.1, 0.2, -0.1, 0.05, 0.0, 0.3]}, index=MONTHS)
    sig = momentum_signal(r, lookback=3, skip=1)  # months t-2 .. t-1
    assert sig["a"].isna().sum() == 2
    assert sig.loc[MONTHS[2], "a"] == pytest.approx(1.1 * 1.2 - 1)
    assert sig.loc[MONTHS[5], "a"] == pytest.approx(1.05 * 1.0 - 1)


def test_momentum_signal_ignores_current_month():
    u = make_universe()
    sig = momentum_signal(u.monthly, 12, 1)
    bumped = u.monthly.copy()
    t = bumped.index[100]
    bumped.loc[t] += 0.5
    assert momentum_signal(bumped, 12, 1).loc[t].equals(sig.loc[t])


def test_wml_weights_legs_and_min_names():
    sig = pd.DataFrame([np.arange(10.0)], index=MONTHS[:1], columns=list("abcdefghij"))
    w = wml_weights(sig, quantile=0.3, min_names=5)
    assert w.iloc[0][["h", "i", "j"]].tolist() == pytest.approx([1 / 3] * 3)
    assert w.iloc[0][["a", "b", "c"]].tolist() == pytest.approx([-1 / 3] * 3)
    assert w.iloc[0].sum() == pytest.approx(0.0)
    assert (wml_weights(sig, min_names=11) == 0).all().all()


def test_portfolio_returns_apply_weights_next_month():
    w = pd.DataFrame({"a": [1.0, 0.0], "b": [-1.0, 0.0]}, index=MONTHS[:2])
    monthly = pd.DataFrame({"a": [0.5, 0.10], "b": [0.5, 0.02]}, index=MONTHS[:2])
    days = pd.bdate_range("2000-02-01", "2000-02-29")
    daily = pd.DataFrame({"a": 0.01, "b": 0.0}, index=days)
    m, d = portfolio_returns(w, monthly, daily)
    assert list(m.index) == [MONTHS[1]]
    assert m.iloc[0] == pytest.approx(0.10 - 0.02)
    assert np.allclose(d, 0.01) and len(d) == len(days)


def test_missing_holding_return_treated_as_cash():
    w = pd.DataFrame({"a": [1.0, 0.0], "b": [-1.0, 0.0]}, index=MONTHS[:2])
    monthly = pd.DataFrame({"a": [0.0, np.nan], "b": [0.0, 0.02]}, index=MONTHS[:2])
    m, _ = portfolio_returns(w, monthly, monthly.iloc[:0])
    assert m.iloc[0] == pytest.approx(-0.02)


def test_forward_returns_and_labels():
    wml = pd.Series([0.01, -0.02, 0.03], index=MONTHS[:3])
    fwd = forward_returns(wml)
    assert fwd.tolist()[:2] == [-0.02, 0.03] and np.isnan(fwd.iloc[2])
    assert make_labels(fwd).tolist()[:2] == [0.0, 1.0]
    gap = forward_returns(wml.drop(MONTHS[1]))
    assert gap.isna().all()  # next row is two months later -> no valid forward return


def test_cpi_respects_release_lag():
    feats = macro_features(
        {
            "CPIAUCNS": pd.Series(
                np.arange(1.0, 31.0), index=pd.date_range("2000-01-01", periods=30, freq="MS")
            )
        }
    )
    # CPI for 2001-01 (value 13) is published in Feb 2001 -> first usable at 2001-02-28.
    assert np.isnan(feats.loc["2001-01-31", "cpi_yoy"])
    assert feats.loc["2001-02-28", "cpi_yoy"] == pytest.approx(13 / 1 - 1)


@pytest.mark.parametrize("cut", ["2001-06-30", "2004-11-30"])
def test_features_have_no_look_ahead(cut):
    """Features at month-end T must be identical whether or not data after T exists."""
    u, macro = make_universe(), make_macro()
    t = pd.Timestamp(cut)

    def feats(universe, macro_data):
        wml_m, wml_d, sig = momentum_portfolio(universe.monthly, universe.daily, 12, 1, 0.3, 5)
        return build_features(
            universe.monthly, universe.daily, sig, wml_m, wml_d, macro_data, FEATURE_GROUPS
        )

    full = feats(u, macro)
    trunc_u = type(u)("trunc", u.daily.loc[:t], u.monthly.loc[:t])
    trunc_macro = {k: v.loc[:t] for k, v in macro.items()}
    trunc = feats(trunc_u, trunc_macro)
    pd.testing.assert_frame_equal(full.loc[:t].dropna(how="all"), trunc.loc[:t].dropna(how="all"))
    assert trunc.loc[t].notna().all()
