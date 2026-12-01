"""Classifiers for the meta-model, with optional time-series-aware tuning."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from momentum_timing.config import ModelConfig

# Deliberately shallow, heavily regularised defaults: ~100-400 monthly observations do not
# support deep trees.
DEFAULT_PARAMS: dict[str, dict[str, Any]] = {
    "xgb": {
        "n_estimators": 200,
        "max_depth": 2,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 5,
    },
    "rf": {"n_estimators": 300, "max_depth": 3, "min_samples_leaf": 5},
    "logit": {"C": 0.1},
}

SEARCH_SPACE: dict[str, dict[str, list[Any]]] = {
    "xgb": {
        "n_estimators": [100, 200, 300],
        "max_depth": [2, 3, 4],
        "learning_rate": [0.01, 0.02, 0.05, 0.1],
    },
    "rf": {
        "n_estimators": [100, 200, 300],
        "max_depth": [2, 3, 4, 6],
        "min_samples_leaf": [3, 5, 10],
    },
    "logit": {"C": [0.01, 0.03, 0.1, 0.3, 1.0]},
}


class ConstantClassifier(ClassifierMixin, BaseEstimator):
    """Predicts the training base rate. Used when a training window has a single class."""

    def fit(self, X: Any, y: Any) -> ConstantClassifier:
        """Store the share of positive labels."""
        self.p_ = float(np.mean(y))
        self.classes_ = np.array([0.0, 1.0])
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        """Return the stored base rate for every row."""
        n = len(X)
        return np.column_stack([np.full(n, 1 - self.p_), np.full(n, self.p_)])


def make_model(cfg: ModelConfig) -> BaseEstimator:
    """Instantiate the configured classifier (unfitted)."""
    params = {**DEFAULT_PARAMS[cfg.name], **cfg.params}
    if cfg.name == "xgb":
        return XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            n_jobs=1,
            random_state=cfg.seed,
            **params,
        )
    if cfg.name == "rf":
        return RandomForestClassifier(random_state=cfg.seed, n_jobs=1, **params)
    if cfg.name == "logit":
        return Pipeline(
            [
                ("scale", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, **params)),
            ]
        )
    raise ValueError(f"unknown model {cfg.name!r}")


def fit_model(cfg: ModelConfig, X: Any, y: Any) -> BaseEstimator:
    """Fit a fresh model on one training window.

    If ``cfg.tune`` is set, hyperparameters are chosen by randomised search with
    ``TimeSeriesSplit`` *inside* the window, so tuning never sees data after the window.
    Windows containing a single class fall back to :class:`ConstantClassifier`.
    """
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return ConstantClassifier().fit(X, y)
    model = make_model(cfg)
    if not cfg.tune:
        return clone(model).fit(X, y)
    space = SEARCH_SPACE[cfg.name]
    if cfg.name == "logit":
        space = {f"clf__{k}": v for k, v in space.items()}
    search = RandomizedSearchCV(
        model,
        space,
        n_iter=cfg.n_iter,
        scoring="roc_auc",
        cv=TimeSeriesSplit(n_splits=4),
        random_state=cfg.seed,
        n_jobs=1,
        error_score=np.nan,
    )
    search.fit(X, y)
    return search.best_estimator_


def feature_importance(model: BaseEstimator, columns: list[str]) -> dict[str, float] | None:
    """Impurity importances (trees) or absolute standardised coefficients (logit)."""
    if isinstance(model, Pipeline):
        coef = getattr(model.named_steps["clf"], "coef_", None)
        return None if coef is None else dict(zip(columns, np.abs(coef[0]), strict=True))
    imp = getattr(model, "feature_importances_", None)
    return None if imp is None else dict(zip(columns, imp, strict=True))
