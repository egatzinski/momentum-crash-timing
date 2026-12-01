"""Run configuration: dataclasses loaded from YAML.

Every experiment is fully described by one :class:`Config`, so a results table can always be
traced back to the YAML file (plus CLI overrides) that produced it.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, is_dataclass, replace
from pathlib import Path
from typing import Any, Literal

import yaml

FEATURE_GROUPS = ("macro", "cross_section", "momentum", "market")


@dataclass(frozen=True)
class DataConfig:
    """Where the asset universe and macro data come from.

    Attributes:
        source: ``"french"`` (Ken French 49 industry portfolios, free) or ``"compustat"``
            (a user-supplied Compustat index-price parquet file, never committed).
        weighting: French industries only: value (``"vw"``) or equal (``"ew"``) weighted.
        compustat_path: path to the parquet file, relative to the working directory.
        compustat_filters: column -> required value, e.g. ``{"indextype": "COMPOSITE"}``.
        min_names: months with fewer valid assets than this are dropped.
        start, end: sample bounds (``YYYY-MM``) applied to the feature matrix.
        cache_dir: download cache for the free data.
        max_abs_log_return_daily, max_abs_log_return_monthly: returns whose absolute log
            return exceeds these bounds are treated as data errors and set to missing
            (index rebasings and redenominations in raw index-level data). ``None`` disables.
    """

    source: Literal["french", "compustat"] = "french"
    weighting: Literal["vw", "ew"] = "vw"
    compustat_path: str | None = None
    compustat_filters: dict[str, str] = field(default_factory=dict)
    min_names: int = 10
    start: str | None = "1990-01"
    end: str | None = None
    cache_dir: str = "data/raw"
    max_abs_log_return_daily: float | None = None
    max_abs_log_return_monthly: float | None = None


@dataclass(frozen=True)
class StrategyConfig:
    """Cross-sectional momentum portfolio.

    The ranking signal at month-end *t* is the cumulative return over months
    ``t-lookback+1 .. t-skip``; e.g. ``lookback=12, skip=1`` is the classic "12-2" signal
    for holding month *t+1*. Long the top ``quantile``, short the bottom ``quantile``,
    equal weight within each leg.
    """

    lookback: int = 12
    skip: int = 1
    quantile: float = 0.3


@dataclass(frozen=True)
class ModelConfig:
    """Meta-model that predicts whether next month's momentum return is positive."""

    name: Literal["xgb", "rf", "logit"] = "xgb"
    params: dict[str, Any] = field(default_factory=dict)
    tune: bool = False
    n_iter: int = 10
    feature_groups: tuple[str, ...] = FEATURE_GROUPS
    seed: int = 42


@dataclass(frozen=True)
class BacktestConfig:
    """Walk-forward settings.

    Attributes:
        train_window: months of training data. Minimum size for an expanding window,
            exact size for a rolling one.
        window_type: ``"expanding"`` or ``"rolling"``.
        retrain_every: refit the model every this many months.
        oos_start: first decision month (``YYYY-MM``). If ``None``, the first month with
            ``train_window`` months of history. Set it explicitly to compare training
            windows on the same out-of-sample period.
        threshold: stay invested when P(momentum return > 0) >= threshold.
        target_vol, max_leverage: parameters of the volatility-scaled benchmark.
    """

    train_window: int = 120
    window_type: Literal["expanding", "rolling"] = "expanding"
    retrain_every: int = 3
    oos_start: str | None = None
    threshold: float = 0.5
    target_vol: float = 0.12
    max_leverage: float = 2.0


@dataclass(frozen=True)
class Config:
    """A complete experiment."""

    name: str = "default"
    data: DataConfig = field(default_factory=DataConfig)
    strategy: StrategyConfig = field(default_factory=StrategyConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    backtest: BacktestConfig = field(default_factory=BacktestConfig)
    output_dir: str = "outputs"

    def __post_init__(self) -> None:
        s, b, m = self.strategy, self.backtest, self.model
        if s.lookback <= s.skip:
            raise ValueError("lookback must exceed skip")
        if not 0 < s.quantile <= 0.5:
            raise ValueError("quantile must be in (0, 0.5]")
        if b.train_window < 24:
            raise ValueError("train_window must be at least 24 months")
        if b.retrain_every < 1:
            raise ValueError("retrain_every must be >= 1")
        unknown = set(m.feature_groups) - set(FEATURE_GROUPS)
        if unknown or not m.feature_groups:
            raise ValueError(f"feature_groups must be a non-empty subset of {FEATURE_GROUPS}")
        if self.data.source == "compustat" and not self.data.compustat_path:
            raise ValueError("compustat source requires data.compustat_path")

    def with_overrides(self, **sections: dict[str, Any]) -> Config:
        """Return a copy with fields replaced, e.g. ``strategy={"lookback": 6}``."""
        changes: dict[str, Any] = {}
        for key, value in sections.items():
            current = getattr(self, key)
            changes[key] = replace(current, **value) if is_dataclass(current) else value
        return replace(self, **changes)

    def to_dict(self) -> dict[str, Any]:
        """Plain-dict form (for saving next to results)."""
        d = asdict(self)
        d["model"]["feature_groups"] = list(self.model.feature_groups)
        return d


_SECTIONS = {
    "data": DataConfig,
    "strategy": StrategyConfig,
    "model": ModelConfig,
    "backtest": BacktestConfig,
}


def config_from_dict(raw: dict[str, Any]) -> Config:
    """Build a :class:`Config` from a nested dict, rejecting unknown keys."""
    kwargs: dict[str, Any] = {}
    for key, value in raw.items():
        if key in _SECTIONS:
            cls = _SECTIONS[key]
            allowed = {f.name for f in fields(cls)}
            extra = set(value) - allowed
            if extra:
                raise ValueError(f"unknown keys in '{key}': {sorted(extra)}")
            value = dict(value)
            if "feature_groups" in value:
                value["feature_groups"] = tuple(value["feature_groups"])
            kwargs[key] = cls(**value)
        elif key in ("name", "output_dir"):
            kwargs[key] = value
        else:
            raise ValueError(f"unknown config section: {key!r}")
    return Config(**kwargs)


def load_config(path: str | Path) -> Config:
    """Load a YAML config file."""
    with Path(path).open(encoding="utf-8") as fh:
        return config_from_dict(yaml.safe_load(fh) or {})
