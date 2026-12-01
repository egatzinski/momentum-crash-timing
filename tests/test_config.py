from __future__ import annotations

from pathlib import Path

import pytest

from momentum_timing.config import Config, config_from_dict, load_config

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def test_defaults_are_valid():
    cfg = Config()
    assert cfg.strategy.lookback == 12 and cfg.backtest.train_window == 120


@pytest.mark.parametrize(
    "overrides",
    [
        {"strategy": {"lookback": 1}},
        {"strategy": {"quantile": 0.6}},
        {"backtest": {"train_window": 12}},
        {"backtest": {"retrain_every": 0}},
        {"model": {"feature_groups": ("macro", "astrology")}},
        {"data": {"source": "compustat"}},
    ],
)
def test_invalid_configs_raise(overrides):
    with pytest.raises(ValueError):
        Config().with_overrides(**overrides)


def test_unknown_keys_rejected():
    with pytest.raises(ValueError, match="unknown keys"):
        config_from_dict({"strategy": {"lookbak": 6}})
    with pytest.raises(ValueError, match="unknown config section"):
        config_from_dict({"strategey": {}})


def test_overrides_and_round_trip():
    cfg = Config().with_overrides(strategy={"lookback": 6}, model={"name": "rf"})
    again = config_from_dict(cfg.to_dict())
    assert again == cfg
    assert again.strategy.lookback == 6 and again.model.name == "rf"


@pytest.mark.parametrize("path", sorted(CONFIG_DIR.glob("*.yaml")), ids=lambda p: p.name)
def test_shipped_configs_load(path):
    cfg = load_config(path)
    assert cfg.name
    if cfg.data.source == "compustat":
        assert cfg.data.compustat_path.startswith("data/")  # relative, gitignored location
