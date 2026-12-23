from __future__ import annotations

import json
from urllib.error import URLError

import numpy as np
import pandas as pd
import pytest

import momentum_timing.pipeline as pipeline_mod
from momentum_timing import metrics
from momentum_timing.cli import main
from momentum_timing.diagnostics import leaky_dataset
from momentum_timing.pipeline import build_dataset, evaluate, run_grid, save

IDX = pd.date_range("2000-01-31", periods=6, freq="ME")


def test_sharpe_sortino_known_values():
    r = pd.Series([0.01, -0.01, 0.02, 0.0], index=IDX[:4])
    assert metrics.sharpe(r) == pytest.approx(r.mean() / r.std() * np.sqrt(12))
    assert metrics.sortino(r) == pytest.approx(r.mean() / np.sqrt(0.0001 / 4) * np.sqrt(12))


def test_drawdown_and_cagr():
    r = pd.Series([0.10, -0.50, 0.20, 0.0], index=IDX[:4])
    # wealth 1.1, 0.55, 0.66 -> max drawdown from 1.1 to 0.55 = 50%
    assert metrics.max_drawdown(r) == pytest.approx(0.5)
    assert metrics.max_drawdown(pd.Series([-0.1], index=IDX[:1])) == pytest.approx(0.1)
    assert metrics.cagr(pd.Series([0.01] * 12)) == pytest.approx(1.01**12 - 1)


def test_jackknife_se_of_mean_matches_classical_formula():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"r": rng.normal(size=50)})
    jk = metrics.jackknife(df, lambda d: d["r"].mean())
    assert jk["std_error"] == pytest.approx(df["r"].std(ddof=1) / np.sqrt(50))
    assert jk["bias"] == pytest.approx(0.0, abs=1e-12)


def test_classification_and_crash_stats():
    label = pd.Series([1, 0, 1, 0])
    prob = pd.Series([0.9, 0.1, 0.8, 0.6])
    c = metrics.classification_stats(label, prob)
    assert c["auc"] == 1.0 and c["accuracy"] == 0.75 and c["share_invested"] == 0.75
    wml = pd.Series(np.linspace(-0.1, 0.1, 10))
    sig = pd.Series([0] + [1] * 9)
    assert metrics.crash_avoidance(wml, sig)["paused_in_worst"] == 1.0


def test_end_to_end_on_synthetic_data(universe, macro, small_cfg, tmp_path):
    ds = build_dataset(small_cfg, universe, macro)
    assert ds.X.notna().all().all() and ds.X.index[0] >= pd.Timestamp("1997-01-31")
    assert ds.X.index.equals(ds.fwd.index)
    result = evaluate(small_cfg, ds)
    assert set(result.performance.index) == {"always_on", "pause", "flip", "vol_scaled"}
    assert len(result.returns) == len(ds.X) - 36
    out = save(result, tmp_path / "run")
    for name in (
        "returns.csv",
        "performance.csv",
        "jackknife.csv",
        "summary.json",
        "performance.png",
    ):
        assert (out / name).exists(), name
    assert json.loads((out / "summary.json").read_text())["universe"] == "synthetic"


def test_leaky_dataset_shifts_features_forward(universe, macro, small_cfg):
    ds = build_dataset(small_cfg, universe, macro)
    leaky = leaky_dataset(ds)
    t = leaky.X.index[5]
    assert leaky.X.loc[t].equals(ds.X.iloc[6])


@pytest.fixture
def patched_loaders(monkeypatch, universe, macro):
    monkeypatch.setattr(pipeline_mod, "load_universe", lambda cfg, refresh=False: universe)
    monkeypatch.setattr(pipeline_mod, "load_macro", lambda cfg, refresh=False: macro)


def test_grid_uses_common_oos_period(patched_loaders, small_cfg):
    grid = run_grid(small_cfg, lookbacks=[6, 12], windows=[36, 48], models=["logit"])
    assert len(grid) == 4
    assert grid.groupby("lookback")["oos_months"].nunique().eq(1).all()
    # rolling windows of different length must train on different data
    for _, g in grid.groupby("lookback"):
        assert g["auc"].nunique() == 2


def test_cli_run(patched_loaders, tmp_path, capsys):
    cfg = tmp_path / "c.yaml"
    cfg.write_text(
        "name: t\ndata: {start: '1997-01', min_names: 5}\nmodel: {name: logit}\n"
        "backtest: {train_window: 36, retrain_every: 12}\n"
        f"output_dir: {tmp_path.as_posix()}/out\n"
    )
    assert main(["run", "--config", str(cfg), "--lookback", "6"]) == 0
    out = capsys.readouterr().out
    assert "always_on" in out and "jackknife" in out
    assert (tmp_path / "out" / "t" / "returns.csv").exists()


@pytest.mark.parametrize("refresh", [False, True])
def test_cli_diagnose_passes_refresh_to_every_loader(
    monkeypatch, tmp_path, universe, macro, refresh
):
    seen = []

    def loader(value):
        def load(*args, refresh=False):
            seen.append(refresh)
            return value

        return load

    monkeypatch.setattr("momentum_timing.data.load_universe", loader(universe))
    monkeypatch.setattr("momentum_timing.data.load_macro", loader(macro))
    umd = pd.Series(0.01, index=universe.monthly.index, name="UMD")
    monkeypatch.setattr("momentum_timing.diagnostics.french.momentum_factor", loader(umd))
    cfg = tmp_path / "c.yaml"
    cfg.write_text(
        "name: t\ndata: {start: '1997-01', min_names: 5}\nmodel: {name: logit}\n"
        "backtest: {train_window: 36, retrain_every: 12}\n"
        f"output_dir: {tmp_path.as_posix()}/out\n"
    )
    flags = ["--refresh"] if refresh else []
    assert main(["diagnose", "--config", str(cfg), *flags]) == 0
    assert seen == [refresh] * 3


def test_cli_reports_failed_download(monkeypatch, capsys):
    def offline(*args, **kwargs):
        raise URLError("no network")

    monkeypatch.setattr("momentum_timing.cli.load_french_file", offline)
    assert main(["download"]) == 2
    assert "no network" in capsys.readouterr().err
