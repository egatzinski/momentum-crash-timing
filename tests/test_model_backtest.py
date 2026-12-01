from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import momentum_timing.backtest as bt_mod
from momentum_timing.backtest import walk_forward
from momentum_timing.config import BacktestConfig, ModelConfig
from momentum_timing.model import ConstantClassifier, feature_importance, fit_model

IDX = pd.date_range("2000-01-31", periods=120, freq="ME")


def toy(seed: int = 0, informative: bool = False):
    rng = np.random.default_rng(seed)
    fwd = pd.Series(rng.normal(0.005, 0.04, len(IDX)), index=IDX)
    y = (fwd > 0).astype(float)
    X = pd.DataFrame(
        {"noise": rng.normal(size=len(IDX)), "noise2": rng.normal(size=len(IDX))}, index=IDX
    )
    if informative:
        X["signal"] = y + rng.normal(0, 0.3, len(IDX))  # knows the future: sanity check only
    vol = pd.Series(0.15, index=IDX)
    return X, y, fwd, vol


@pytest.mark.parametrize("name", ["xgb", "rf", "logit"])
def test_models_fit_and_predict_probabilities(name):
    X, y, *_ = toy()
    model = fit_model(ModelConfig(name=name), X, y)
    p = model.predict_proba(X)[:, 1]
    assert p.shape == (len(X),) and ((p >= 0) & (p <= 1)).all()
    imp = feature_importance(model, list(X.columns))
    assert imp is not None and set(imp) == set(X.columns)


def test_single_class_window_falls_back_to_constant():
    X, *_ = toy()
    model = fit_model(ModelConfig(name="xgb"), X, np.ones(len(X)))
    assert isinstance(model, ConstantClassifier)
    assert (model.predict_proba(X)[:, 1] == 1.0).all()


def test_nested_tuning_runs():
    X, y, *_ = toy()
    model = fit_model(ModelConfig(name="logit", tune=True, n_iter=3), X, y)
    assert hasattr(model, "predict_proba")


@pytest.mark.parametrize("window_type", ["expanding", "rolling"])
def test_walk_forward_never_trains_on_the_future(monkeypatch, window_type):
    X, y, fwd, vol = toy()
    calls = []
    real_fit = bt_mod.fit_model

    def spy(cfg, X_train, y_train):
        calls.append((X_train.index[0], X_train.index[-1], len(X_train)))
        return real_fit(cfg, X_train, y_train)

    monkeypatch.setattr(bt_mod, "fit_model", spy)
    bt = BacktestConfig(train_window=48, window_type=window_type, retrain_every=12)
    res, _ = walk_forward(X, y, fwd, vol, ModelConfig(name="logit"), bt)

    decisions = res.index - pd.offsets.MonthEnd(1)
    assert decisions[0] == IDX[48]
    assert len(calls) == int(np.ceil(len(res) / 12))
    for k, (_, last_train, n) in enumerate(calls):
        decision = decisions[k * 12]
        assert last_train < decision  # label of last_train (= return of last_train+1) is known
        if window_type == "rolling":
            assert n == 48


def test_strategy_returns_and_alignment():
    X, y, fwd, vol = toy()
    res, _ = walk_forward(
        X, y, fwd, vol, ModelConfig(name="logit"), BacktestConfig(train_window=36, target_vol=0.12)
    )
    decisions = res.index - pd.offsets.MonthEnd(1)
    assert (res["wml"].to_numpy() == fwd.loc[decisions].to_numpy()).all()
    assert np.allclose(res["pause"], res["signal"] * res["wml"])
    assert np.allclose(res["flip"], np.where(res["signal"] == 1, res["wml"], -res["wml"]))
    assert np.allclose(res["vol_scaled"], 0.8 * res["wml"])  # 0.12 / 0.15


def test_oos_start_and_errors():
    X, y, fwd, vol = toy()
    res, _ = walk_forward(
        X,
        y,
        fwd,
        vol,
        ModelConfig(name="logit"),
        BacktestConfig(train_window=36, oos_start="2007-01"),
    )
    assert res.index[0] == pd.Timestamp("2007-02-28")
    with pytest.raises(ValueError, match="NaNs"):
        walk_forward(X.where(X > 0), y, fwd, vol, ModelConfig(), BacktestConfig(train_window=36))
    with pytest.raises(ValueError, match="not enough data"):
        walk_forward(X, y, fwd, vol, ModelConfig(), BacktestConfig(train_window=200))


def test_machinery_detects_real_signal():
    """If a feature genuinely predicts the label, the walk-forward AUC must be high."""
    from sklearn.metrics import roc_auc_score

    X, y, fwd, vol = toy(informative=True)
    res, _ = walk_forward(
        X, y, fwd, vol, ModelConfig(name="logit"), BacktestConfig(train_window=36)
    )
    assert roc_auc_score(res["label"], res["prob"]) > 0.9
