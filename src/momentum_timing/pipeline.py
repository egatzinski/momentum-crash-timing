"""End-to-end experiment: data -> portfolio -> features -> walk-forward -> metrics."""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from momentum_timing import metrics
from momentum_timing.backtest import STRATEGIES, walk_forward
from momentum_timing.config import Config
from momentum_timing.data import Universe, load_macro, load_universe
from momentum_timing.features import build_features
from momentum_timing.labels import forward_returns, make_labels
from momentum_timing.portfolios import momentum_portfolio

log = logging.getLogger(__name__)


@dataclass
class Dataset:
    """Model-ready data for one universe and strategy configuration."""

    X: pd.DataFrame
    y: pd.Series
    fwd: pd.Series
    wml_monthly: pd.Series
    wml_vol: pd.Series
    universe: str


@dataclass
class RunResult:
    """Output of :func:`run`."""

    config: Config
    dataset: Dataset
    returns: pd.DataFrame
    performance: pd.DataFrame
    classification: dict[str, float]
    crashes: dict[str, float]
    jackknife: pd.DataFrame
    importances: pd.DataFrame


def build_dataset(
    cfg: Config, universe: Universe, macro: Mapping[str, pd.Series] | None
) -> Dataset:
    """Construct features, labels and forward returns, restricted to complete rows."""
    s = cfg.strategy
    wml_m, wml_d, signal = momentum_portfolio(
        universe.monthly, universe.daily, s.lookback, s.skip, s.quantile, cfg.data.min_names
    )
    X = build_features(
        universe.monthly,
        universe.daily,
        signal,
        wml_m,
        wml_d,
        macro,
        cfg.model.feature_groups,
        s.quantile,
    )
    fwd = forward_returns(wml_m)
    X = X.reindex(fwd.index)
    if cfg.data.start:
        X = X.loc[pd.Timestamp(cfg.data.start) + pd.offsets.MonthEnd(0) :]
    if cfg.data.end:
        X = X.loc[: pd.Timestamp(cfg.data.end) + pd.offsets.MonthEnd(0)]
    X = X.dropna()
    fwd = fwd.reindex(X.index).dropna()
    X = X.loc[fwd.index]
    vol = (wml_d.rolling(126, min_periods=100).std().resample("ME").last() * (252**0.5)).reindex(
        X.index
    )
    return Dataset(
        X=X,
        y=make_labels(fwd),
        fwd=fwd,
        wml_monthly=wml_m,
        wml_vol=vol,
        universe=universe.name,
    )


def evaluate(cfg: Config, ds: Dataset) -> RunResult:
    """Walk-forward backtest plus all statistics for a prepared dataset."""
    res, imp = walk_forward(ds.X, ds.y, ds.fwd, ds.wml_vol, cfg.model, cfg.backtest)
    returns = res[list(STRATEGIES)]
    return RunResult(
        config=cfg,
        dataset=ds,
        returns=res,
        performance=metrics.perf_table(returns),
        classification=metrics.classification_stats(
            res["label"], res["prob"], cfg.backtest.threshold
        ),
        crashes=metrics.crash_avoidance(res["wml"], res["signal"]),
        jackknife=metrics.jackknife_table(returns),
        importances=imp,
    )


def run(cfg: Config, refresh: bool = False) -> RunResult:
    """Load data and run one experiment."""
    universe = load_universe(cfg.data, refresh=refresh)
    macro = load_macro(cfg.data, refresh=refresh) if "macro" in cfg.model.feature_groups else None
    return evaluate(cfg, build_dataset(cfg, universe, macro))


def save(result: RunResult, out_dir: str | Path) -> Path:
    """Write config, returns, tables and plots to ``out_dir``."""
    from momentum_timing import plots

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(
        json.dumps(result.config.to_dict(), indent=2), encoding="utf-8"
    )
    result.returns.to_csv(out / "returns.csv")
    result.performance.to_csv(out / "performance.csv")
    result.jackknife.to_csv(out / "jackknife.csv")
    result.importances.to_csv(out / "importances.csv")
    summary = {
        "universe": result.dataset.universe,
        "sample": [str(result.dataset.X.index[0].date()), str(result.dataset.X.index[-1].date())],
        "oos": [str(result.returns.index[0].date()), str(result.returns.index[-1].date())],
        "classification": result.classification,
        "crashes": result.crashes,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plots.save_all(result, out)
    return out


def summary_row(result: RunResult) -> dict[str, float | str | int]:
    """One line of the lookback x window x model grid."""
    c = result.config
    p = result.performance
    jk = result.jackknife
    return {
        "lookback": c.strategy.lookback,
        "train_window": c.backtest.train_window,
        "model": c.model.name,
        "oos_months": len(result.returns),
        "auc": result.classification["auc"],
        "share_invested": result.classification["share_invested"],
        "sharpe_always_on": p.loc["always_on", "sharpe"],
        "sharpe_pause": p.loc["pause", "sharpe"],
        "sharpe_flip": p.loc["flip", "sharpe"],
        "sharpe_vol_scaled": p.loc["vol_scaled", "sharpe"],
        "d_sharpe_pause": jk.loc[("pause", "sharpe_minus_always_on"), "estimate"],
        "d_sharpe_pause_se": jk.loc[("pause", "sharpe_minus_always_on"), "std_error"],
        "mdd_always_on": p.loc["always_on", "max_drawdown"],
        "mdd_pause": p.loc["pause", "max_drawdown"],
    }


def run_grid(
    cfg: Config,
    lookbacks: Sequence[int],
    windows: Sequence[int],
    models: Sequence[str],
    refresh: bool = False,
) -> pd.DataFrame:
    """Sweep lookback x training window x model on a common out-of-sample period.

    All runs for a given lookback start trading on the same month (the first month with
    ``max(windows)`` months of history), so training windows are compared like-for-like.
    Windows are **rolling** here: with an expanding window and a common start date every
    run would train on identical data and the window length would have no effect.
    """
    universe = load_universe(cfg.data, refresh=refresh)
    macro = load_macro(cfg.data, refresh=refresh) if "macro" in cfg.model.feature_groups else None
    rows = []
    for lb in lookbacks:
        lb_cfg = cfg.with_overrides(strategy={"lookback": lb})
        ds = build_dataset(lb_cfg, universe, macro)
        oos_start = ds.X.index[max(windows)].strftime("%Y-%m")
        for w in windows:
            for m in models:
                run_cfg = lb_cfg.with_overrides(
                    backtest={"train_window": w, "oos_start": oos_start, "window_type": "rolling"},
                    model={"name": m},
                )
                log.info("lookback=%s window=%s model=%s", lb, w, m)
                rows.append(summary_row(evaluate(run_cfg, ds)))
    return pd.DataFrame(rows)
