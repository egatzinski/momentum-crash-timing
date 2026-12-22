"""Command-line interface: ``python -m momentum_timing <command>``."""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from momentum_timing.config import Config, load_config
from momentum_timing.data import fred
from momentum_timing.data.french import FILES
from momentum_timing.data.french import _load as load_french_file
from momentum_timing.pipeline import run, run_grid, save


def _config(args: argparse.Namespace) -> Config:
    cfg = load_config(args.config) if args.config else Config()
    overrides: dict[str, dict] = {"strategy": {}, "backtest": {}, "model": {}}
    if getattr(args, "lookback", None):
        overrides["strategy"]["lookback"] = args.lookback
    if getattr(args, "window", None):
        overrides["backtest"]["train_window"] = args.window
    if getattr(args, "model", None):
        overrides["model"]["name"] = args.model
    if getattr(args, "tune", False):
        overrides["model"]["tune"] = True
    cfg = cfg.with_overrides(**{k: v for k, v in overrides.items() if v})
    if cfg.model.tune and not cfg.name.endswith("_tuned"):
        cfg = cfg.with_overrides(name=f"{cfg.name}_tuned")
    return cfg


def cmd_download(args: argparse.Namespace) -> int:
    """Download and cache all free data."""
    cfg = _config(args)
    for key in FILES:
        df = load_french_file(key, cfg.data.cache_dir, refresh=args.refresh)
        print(f"french  {key:<20} {df.index[0].date()} .. {df.index[-1].date()}  {df.shape}")
    for sid in fred.SERIES:
        s = fred.load_series(sid, cfg.data.cache_dir, refresh=args.refresh)
        print(f"fred    {sid:<20} {s.index[0].date()} .. {s.index[-1].date()}  n={len(s)}")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    """Run one experiment and save its outputs."""
    cfg = _config(args)
    result = run(cfg, refresh=args.refresh)
    out = save(result, Path(cfg.output_dir) / cfg.name)
    pd.set_option("display.width", 140)
    print(f"universe: {result.dataset.universe}")
    print(
        f"features {result.dataset.X.shape[1]}, sample {result.dataset.X.index[0]:%Y-%m}.."
        f"{result.dataset.X.index[-1]:%Y-%m}, out-of-sample {result.returns.index[0]:%Y-%m}.."
        f"{result.returns.index[-1]:%Y-%m} ({len(result.returns)} months)"
    )
    print("\nperformance (monthly WML, zero-cost; Sharpe without risk-free):")
    print(result.performance.round(3).to_string())
    print("\nclassification:", {k: round(v, 3) for k, v in result.classification.items()})
    print("crash months:", {k: round(v, 3) for k, v in result.crashes.items()})
    print("\njackknife:")
    print(result.jackknife.round(3).to_string())
    print(f"\noutputs written to {out}")
    return 0


def cmd_grid(args: argparse.Namespace) -> int:
    """Sweep lookback x training window x model."""
    cfg = _config(args)
    grid = run_grid(cfg, args.lookbacks, args.windows, args.models, refresh=args.refresh)
    out = Path(cfg.output_dir) / f"{cfg.name}_grid.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    grid.to_csv(out, index=False)
    pd.set_option("display.width", 200)
    print(grid.round(3).to_string(index=False))
    print(f"\nwritten to {out}")
    return 0


def cmd_diagnose(args: argparse.Namespace) -> int:
    """Portfolio sanity check against Fama-French UMD, and the look-ahead leakage demo."""
    from momentum_timing.data import load_macro, load_universe
    from momentum_timing.diagnostics import leakage_demo, umd_check
    from momentum_timing.pipeline import build_dataset

    cfg = _config(args)
    universe = load_universe(cfg.data, refresh=args.refresh)
    macro = load_macro(cfg.data, refresh=args.refresh)
    ds = build_dataset(cfg, universe, macro)
    pd.set_option("display.width", 160)
    check = umd_check(ds.wml_monthly, cfg.data.cache_dir, cfg.data.start, refresh=args.refresh)
    print(f"WML ({universe.name}, {cfg.strategy.lookback}m) vs Fama-French UMD:")
    print({k: round(v, 3) for k, v in check.items()})
    demo = leakage_demo(cfg, universe, macro)
    print("\nlook-ahead demo (original feature types, same out-of-sample months):")
    print(demo.round(3).to_string())
    out = Path(cfg.output_dir) / f"{cfg.name}_leakage.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    demo.to_csv(out)
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Construct the argument parser."""
    parser = argparse.ArgumentParser(
        prog="python -m momentum_timing",
        description="ML meta-model for timing cross-sectional momentum.",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--config", type=Path, help="YAML config (default: built-in defaults)")
        p.add_argument("--refresh", action="store_true", help="re-download cached data")

    p = sub.add_parser("download", help="download and cache the free data")
    common(p)
    p.set_defaults(func=cmd_download)

    p = sub.add_parser("run", help="run one experiment")
    common(p)
    p.add_argument("--lookback", type=int)
    p.add_argument("--window", type=int, help="training window in months")
    p.add_argument("--model", choices=["xgb", "rf", "logit"])
    p.add_argument("--tune", action="store_true", help="nested hyperparameter search per refit")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("diagnose", help="UMD sanity check and look-ahead leakage demo")
    common(p)
    p.add_argument("--lookback", type=int)
    p.add_argument("--model", choices=["xgb", "rf", "logit"])
    p.set_defaults(func=cmd_diagnose)

    p = sub.add_parser("grid", help="lookback x window x model sweep")
    common(p)
    p.add_argument("--lookbacks", type=int, nargs="+", default=[3, 6, 12, 24, 36])
    p.add_argument("--windows", type=int, nargs="+", default=[60, 90, 120])
    p.add_argument("--models", nargs="+", default=["xgb", "rf", "logit"])
    p.set_defaults(func=cmd_grid)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        return args.func(args)
    except (OSError, ValueError) as exc:  # missing file, failed download, bad config
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
