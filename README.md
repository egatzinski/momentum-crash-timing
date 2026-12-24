# momentum-crash-timing

[![CI](https://github.com/egatzinski/momentum-crash-timing/actions/workflows/ci.yml/badge.svg)](https://github.com/egatzinski/momentum-crash-timing/actions/workflows/ci.yml)

**Question:** can a machine-learning meta-model, given macro conditions and the state of the
cross-section, tell when to step out of a cross-sectional momentum strategy before it crashes?

**Answer from these experiments: not reliably.**
- With look-ahead removed, the meta-model's out-of-sample AUC averages **0.50** across 45
  configurations.
- Pausing momentum on its signal beats plain momentum's Sharpe ratio in 20 of those 45, and
  never by more than two jackknife standard errors.
- A simple, model-free rule, **volatility-scaling** (Barroso & Santa-Clara, 2015), beats plain
  momentum at all 5 lookbacks tested. The gain is clear at 24 and 36 months, borderline
  at 12, and within noise at 3 and 6.
- The original version of this research looked better mainly because of a look-ahead bug,
  which is documented and measured below.

## Method

```
universe (49 industries or Compustat indices)
  -> momentum portfolio: long top 30% / short bottom 30% on returns over months t-L+1..t-1
  -> features known at the close of month t (macro, cross-section, momentum, market)
  -> label: is the momentum return of month t+1 positive?
  -> walk-forward meta-model (XGBoost / random forest / logistic), refit every 3 months
  -> strategies: always_on | pause (cash when P(up) < 0.5) | flip (short when P(up) < 0.5)
                 | vol_scaled (no model: 12% vol target from trailing 126-day WML vol)
```

- **Data (free, reproducible).**
  - Assets: [Ken French](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html)
    49 value-weighted industry portfolios, daily and monthly.
  - Macro, from [FRED](https://fred.stlouisfed.org): VIX, the 10y−2y Treasury slope, the
    Baa−10y credit spread, CPI inflation, and the Philadelphia Fed manufacturing index as a
    free stand-in for PMI.
  - `python -m momentum_timing download` caches everything under `data/`. Nothing is
    committed.
- **Compustat (optional, licensed).** `configs/compustat_*.yaml` run the same pipeline on a
  user-supplied Compustat daily index-price export. The file is never in the repository.
- **Features (20).**
  - Macro, each lagged by its publication delay: CPI for month *m* is only used from the end
    of *m+1*.
  - Cross-sectional dispersion, skewness, kurtosis and 63-day average pairwise correlation.
  - Momentum's own 1- and 12-month return and 126-day volatility (Barroso & Santa-Clara).
  - The 24-month market return and a bear-market flag (Daniel & Moskowitz, 2016).
- **Configurable** in YAML or the CLI: momentum lookback (3/6/12/24/36 months), training
  window (60/90/120 months, expanding or rolling), model, feature groups, and nested
  hyperparameter tuning.
- **Metrics.** Annualised return and volatility, Sharpe, Sortino, Calmar, max drawdown
  (compounded), hit rate, and AUC. Delete-one **jackknife** bias and standard error, including
  for the *difference* in Sharpe ratio between each strategy and plain momentum. WML is a
  zero-cost long-short portfolio, so no risk-free rate is subtracted.

### Avoiding look-ahead bias

The rule throughout: row *t* may only use information available at the close of month *t*,
and it predicts month *t+1*. The tests enforce it.

- **Point-in-time features.** Features computed on data truncated at month *T* must equal
  those computed on the full sample, for every month up to *T*.
- **No future in training.** A spy wrapped around the model asserts that every refit trains
  only on rows whose labels were already known.
- **Tuning inside the window.** Hyperparameter search runs *inside* each training window
  (`--tune`), never once on the full sample.
- **Publication lags.** CPI is shifted by its release delay.

The original notebooks broke this rule in two ways:
- **Same-month features.** They used end-of-month-*t* features (including VIX and the
  cross-sectional return moments *of month t*) to predict month *t*'s momentum return.
- **Tuning on the future.** Hyperparameters were tuned once on the first 80% of the sample,
  then reused in a "walk-forward" test that started earlier.

`python -m momentum_timing diagnose` measures the first problem on identical months and
features:

| alignment | AUC | Sharpe: always on | Sharpe: pause | Sharpe: flip |
|---|---|---|---|---|
| correct (features at *t* predict *t+1*) | 0.484 | 0.248 | 0.123 | −0.066 |
| leaky (features at *t+1* "predict" *t+1*) | 0.519 | 0.232 | **0.445** | **0.467** |

The leak alone lifts the Sharpe of pausing by 0.32 (0.123 to 0.445) and of flipping by
0.53 (−0.066 to 0.467).

**Sanity check on the portfolio construction:** the 12-month industry WML correlates
**0.85** with the Fama-French UMD factor (1990–2026, 441 months). Its mean is 5.6% a year
against UMD's 5.5%.

## Results

The free-data results use the Ken French files built from the 202609 CRSP database. Ken French
revises past returns with each monthly update, so a fresh download gives slightly different values:
with the 202610 files the headline AUC is 0.469 instead of 0.465, so there is still no skill.

### Headline run

`python -m momentum_timing run --config configs/default.yaml` uses 12-month momentum on 49
industries, XGBoost and a 120-month expanding window. It trades out of sample from 2000-03 to
2026-09 (319 months).

| strategy | ann. return | ann. vol | Sharpe | Sortino | max drawdown | Calmar | worst month |
|---|---|---|---|---|---|---|---|
| always_on | 3.3% | 14.0% | 0.24 | 0.33 | 43.5% | 0.05 | −26.3% |
| pause | 0.2% | 11.6% | 0.01 | 0.02 | 56.1% | −0.01 | −26.3% |
| flip | −3.0% | 14.0% | −0.22 | −0.28 | 73.9% | −0.05 | −26.3% |
| vol_scaled | 5.3% | 11.9% | **0.45** | **0.71** | **21.5%** | 0.22 | −9.0% |

- **The meta-model has no skill here.** Its out-of-sample AUC is **0.465**. It stepped out in
  34% of the 32 worst momentum months, against 36% of all months.
- **Pausing hurts.** The Sharpe difference against always-on is −0.22, with jackknife
  SE 0.11 (t = −2.0).
- **Volatility-scaling helps.** Its Sharpe is +0.21 higher than always-on (SE 0.10,
  t = 2.1), and its max drawdown is halved.
- **Tuning doesn't rescue it.** With hyperparameter search nested in every training window
  (`--tune`), AUC is 0.478 and pause has Sharpe 0.185 against 0.237. The difference is
  −0.05 (SE 0.15).

![performance](docs/figures/performance.png)

### Lookback × training window × model

`python -m momentum_timing grid` runs 5 lookbacks × 3 *rolling* windows × 3 models = 45
configurations. All runs for a lookback share the same 319 out-of-sample months.

| lookback | Sharpe always_on | Sharpe vol_scaled | AUC range | Δ Sharpe (pause − always_on), 9 runs |
|---|---|---|---|---|
| 3m | 0.06 | 0.20 | 0.53 – 0.60 | −0.07 … +0.24 (8 of 9 > 0) |
| 6m | 0.13 | 0.26 | 0.48 – 0.53 | −0.25 … +0.12 |
| 12m | 0.24 | 0.45 | 0.44 – 0.51 | −0.20 … +0.04 |
| 24m | −0.02 | 0.25 | 0.44 – 0.51 | −0.20 … +0.18 |
| 36m | −0.14 | 0.17 | 0.47 – 0.52 | −0.11 … +0.07 |

- **Pausing is a coin flip.** It beats always-on in 20 of 45 configurations. None of the
  improvements exceeds 2 jackknife standard errors, while one deterioration does.
  Pausing does lower max drawdown in 37 of 45, mostly by holding less risk overall.
- **Only 3-month momentum shows a pattern.** AUC is 0.53–0.60 across all nine
  model/window pairs. But 3-month momentum barely earns anything to protect (Sharpe 0.06),
  and no improvement in Sharpe is statistically distinguishable from zero.
- **Volatility-scaling beats plain momentum at every lookback.** It uses neither the model nor
  the training window, so this is 5 comparisons, not 45. The gain is clear at 24 and 36 months. At
  12 it is borderline, because these standard errors ignore serial correlation and are likely too
  small (see Limitations). At 3 and 6 it is within noise:

| lookback | Δ Sharpe (vol_scaled − always_on) | jackknife SE | t |
|---|---|---|---|
| 3m | +0.14 | 0.09 | 1.6 |
| 6m | +0.13 | 0.10 | 1.3 |
| 12m | +0.21 | 0.10 | 2.1 |
| 24m | +0.27 | 0.09 | 3.1 |
| 36m | +0.30 | 0.08 | 3.8 |

From `python -m momentum_timing run --config configs/default.yaml --lookback <months>`.

### Compustat index universes

These runs use a licensed file, not included. Settings: 12-month momentum, XGBoost, a 120-month
expanding window, out of sample 2012-02 to 2025-05 (160 months). Index levels with
|log return| > 1 per month or > 0.5 per day are treated as data errors; that removed
14, 1 and 33 monthly returns in the three universes.

| universe | indices | Sharpe always_on | Sharpe pause | Δ (SE) | Sharpe vol_scaled | AUC |
|---|---|---|---|---|---|---|
| global composite indices | ~103 | 1.13 | 1.01 | −0.12 (0.12) | 1.12 | 0.500 |
| North American composites | ~9 | 0.85 | 0.71 | −0.15 (0.14) | 0.91 | 0.494 |
| North American S&P sector/industry | ~968 | 0.25 | −0.02 | −0.28 (0.19) | 0.43 | 0.452 |

The meta-model reduces Sharpe in every universe. Cross-country index momentum is strong on
its own (Sharpe 1.13 over 2012–2025). The North American composite universe is very thin: a
30% leg there is 2–3 indices.

## Quick start

```bash
pip install -r requirements-dev.txt && pip install -e .
python -m momentum_timing download                                   # Ken French + FRED, ~6 MB
python -m momentum_timing run --config configs/default.yaml          # headline run -> outputs/
python -m momentum_timing run --config configs/default.yaml --lookback 6 --window 90 --model rf
python -m momentum_timing run --config configs/default.yaml --tune   # nested tuning (slow)
python -m momentum_timing diagnose --config configs/default.yaml     # UMD check + leakage demo
python -m momentum_timing grid --config configs/default.yaml         # 45-run sweep (~25 min)
pytest                                                               # offline, synthetic data
```

`notebooks/results.ipynb` reproduces the headline results by calling the package.

## Layout

```
src/momentum_timing/
  config.py        dataclass configs loaded from YAML
  data/            french.py, fred.py (download + cache), compustat.py (user-supplied file)
  portfolios.py    momentum signal, WML weights, monthly and daily WML returns
  features.py      point-in-time macro / cross-section / momentum / market features
  labels.py        forward WML return and binary label
  model.py         XGBoost, random forest, logistic; nested time-series tuning
  backtest.py      walk-forward loop and the four strategies
  metrics.py       performance statistics, classification, crash avoidance, jackknife
  diagnostics.py   UMD sanity check and look-ahead leakage demo
  pipeline.py      experiment, grid and output writing
  cli.py           python -m momentum_timing {download, run, diagnose, grid}
configs/           default.yaml (free data), compustat_*.yaml (licensed data)
tests/             58 tests, incl. look-ahead, walk-forward and grid-consistency checks
```

## Limitations

- Industry momentum is not stock momentum. The two are highly correlated here (0.85),
  but 49 industries is a small cross-section.
- No transaction costs. Pausing would save some trading, and flipping would add some.
- Monthly decisions only, with a fixed 0.5 probability threshold.
- The Philadelphia Fed index stands in for ISM PMI, which is no longer freely distributed.
- Jackknife standard errors treat months as exchangeable. They ignore the serial correlation
  in momentum returns, so they are, if anything, too small. That only strengthens the
  conclusion that pausing does not help.

## References

- Barroso, P. & Santa-Clara, P. (2015). Momentum has its moments. *Journal of Financial Economics*.
- Daniel, K. & Moskowitz, T. (2016). Momentum crashes. *Journal of Financial Economics*.
- Moskowitz, T. & Grinblatt, M. (1999). Do industries explain momentum? *Journal of Finance*.
- Data: Kenneth R. French Data Library; FRED, Federal Reserve Bank of St. Louis.

## License

MIT. See [LICENSE](LICENSE).
