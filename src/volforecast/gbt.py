"""Pooled gradient-boosted trees (LightGBM).

Pooled GBT: one model fit on every stock-week of a window.

`PooledGBT` is a scikit-learn regressor with
`pipeline.walk_forward` for refitting, back-transform, and `metrics.compare` for scoring.
It reads the feature blocks of `models.BLOCKS`, so a block added there reaches the trees.
`drop_blocks` leaves blocks out, for Q2's drop-one-block refits.

Two training losses, both on the log target `y`:

- `"l2"`: squared error.
  The raw score estimates the mean log variance.
  `walk_forward`'s smearing factor (Duan, 1983) turns it into a variance forecast.
- `"qlike"`: QLIKE (Patton, 2011), the loss the project scores.
  With `f` the log variance forecast, `QLIKE = exp(y - f) - (y - f) - 1`.
  The gradient in `f` is `1 - exp(y - f)` and its Hessian `exp(y - f)`,
  so LightGBM takes Newton steps on it directly.
  Each Newton step sets the sum of the gradients in a leaf to about zero,
  so `mean(exp(y - f))` is about 1 on the training rows
  and `walk_forward`'s smearing factor stays close to 1.
  The raw score is the log of the expected variance, which lies above the mean log variance,
  so this model's MSE on logs is higher by design: compare it on QLIKE.

The number of trees is chosen by early stopping on the last `holdout_weeks` of each training window,
with the same 7-day embargo as `walk_forward` (`pipeline.fit_rows`).
The model is then refit on the whole window with that many trees.
-> no fit reads a row of the period it forecasts
Trees take raw features and missing values.
- `sic2` is categorical with a fixed list of codes, so every window sees the same categories.
"""

from collections.abc import Iterable, Sequence
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_is_fitted

from volforecast.models import BLOCKS
from volforecast.pipeline import fit_rows

OBJECTIVES = ("l2", "qlike")
SIC2_CODES = [f"{i:02d}" for i in range(100)]  # every two-digit SIC code (fixed ex ante)
_CLIP = 30.0  # bound on y, against overflow in the first rounds


def feature_columns(
    columns: Iterable[str],
    drop_blocks: Iterable[str] = (),
    blocks: dict[str, list[str]] | None = None,
) -> list[str]:
    """The columns of `blocks` (default `models.BLOCKS`) present in `columns`, in block order`."""
    blocks = BLOCKS if blocks is None else blocks
    drop = set(drop_blocks)
    if unknown := drop - set(blocks):
        raise ValueError(f"unknown blocks: {sorted(unknown)}")
    present = set(columns)
    return [c for name, cols in blocks.items() if name not in drop for c in cols if c in present]


def design(X: pd.DataFrame, features: Sequence[str]) -> pd.DataFrame:
    """The input matrix: the feature columns, with `sic2` as a fixed categorical."""
    x = X[list(features)]
    if "sic2" in x:
        sic2 = pd.Categorical(x["sic2"].astype("string"), categories=SIC2_CODES)
        x = x.assign(sic2=sic2)
    return x


def qlike(y: np.ndarray, log_var: np.ndarray) -> np.ndarray:
    """QLIKE per row of a log variance forecast against a log variance target."""
    u = np.clip(y - log_var, -_CLIP, _CLIP)
    return np.exp(u) - u - 1


def initial_score(y: np.ndarray, objective: str) -> float:
    """The best constant forecast under each loss: the score every tree adds to."""
    # argmin_c mean QLIKE(y, c) = log mean exp(y)
    if objective == "qlike":
        m = y.max()
        return float(m + np.log(np.mean(np.exp(y - m))))
    return float(y.mean())


def _label(data: lgb.Dataset) -> np.ndarray:
    """The labels of a LightGBM dataset as floats."""
    return np.asarray(data.get_label(), float)


def _qlike_objective(preds: np.ndarray, data: lgb.Dataset) -> tuple[np.ndarray, np.ndarray]:
    """Gradient and Hessian of QLIKE in the raw score."""
    e = np.exp(np.clip(_label(data) - preds, -_CLIP, _CLIP))
    return 1.0 - e, e


def _qlike_metric(preds: np.ndarray, data: lgb.Dataset) -> tuple[str, float, bool]:
    """Mean QLIKE, for early stopping (lower the better)."""
    return "qlike", float(qlike(_label(data), preds).mean()), False


class PooledGBT(BaseEstimator, RegressorMixin):
    """LightGBM on every block of `models.BLOCKS`,fit on all companies at once.

    Args:
        objective: `"l2"` (squared error of the log) or `"qlike"`.
        learning_rate, num_leaves, min_data_in_leaf, feature_fraction, bagging_fraction,
            lambda_l2: LightGBM's parameters of the same names.
        max_trees: the most trees; early stopping usually ends sooner.
        early_stopping: rounds without improvement on the holdout before boosting stops.
        holdout_weeks: the last weeks of each training window that pick the number of trees;
            None grows `max_trees` trees on the whole window.
        drop_blocks: names in `models.BLOCKS` to leave out (Q2).
        seed: seed for LightGBM's row and feature sampling.
    """

    def __init__(  # noqa: D107
        self,
        objective: str = "l2",
        learning_rate: float = 0.05,
        num_leaves: int = 63,
        min_data_in_leaf: int = 1000,  # a noisy target: each leaf needs many stock-weeks
        feature_fraction: float = 0.5,
        bagging_fraction: float = 0.7,
        lambda_l2: float = 10.0,
        max_trees: int = 2000,
        early_stopping: int = 100,
        holdout_weeks: int | None = 52,
        drop_blocks: tuple[str, ...] = (),
        seed: int = 0,
        blocks: dict[str, list[str]] | None = None,  # default: models.BLOCKS
    ) -> None:
        self.objective = objective
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.min_data_in_leaf = min_data_in_leaf
        self.feature_fraction = feature_fraction
        self.bagging_fraction = bagging_fraction
        self.lambda_l2 = lambda_l2
        self.max_trees = max_trees
        self.early_stopping = early_stopping
        self.holdout_weeks = holdout_weeks
        self.drop_blocks = drop_blocks
        self.seed = seed
        self.blocks = blocks

    def _params(self) -> dict[str, Any]:
        return {
            "learning_rate": self.learning_rate,
            "num_leaves": self.num_leaves,
            "min_data_in_leaf": self.min_data_in_leaf,
            "feature_fraction": self.feature_fraction,
            "bagging_fraction": self.bagging_fraction,
            "bagging_freq": 1 if self.bagging_fraction < 1 else 0,
            "lambda_l2": self.lambda_l2,
            "boost_from_average": False,  # the labels are already centred on `init_`
            "seed": self.seed,
            "deterministic": True,
            "force_row_wise": True,
            "verbosity": -1,
        }

    def holdout(self, week: pd.Series) -> tuple[np.ndarray, np.ndarray]:
        """Masks of the rows that fit the trees and the rows that stop them early.

        The holdout is the last `holdout_weeks` weeks of `week`.
        The fitting rows are those whose target week ended before it (`pipeline.fit_rows`),
        so the week just before the holdout belongs to neither.
        """
        if self.holdout_weeks is None:
            return np.ones(len(week), bool), np.zeros(len(week), bool)
        start = week.max() - pd.Timedelta(weeks=self.holdout_weeks - 1)
        fit_index = fit_rows(week.to_frame("week"), start).index
        return week.index.isin(fit_index), (week >= start).to_numpy()

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> "PooledGBT":
        """Fit on the rows of `X`: `week` and the feature columns; rows missing `y` are skipped."""
        if self.objective not in OBJECTIVES:
            raise ValueError(f"objective must be one of {OBJECTIVES}, got {self.objective!r}")
        y = np.asarray(y, float)
        keep = np.isfinite(y)
        X, y = X[keep], y[keep]
        self.features_ = feature_columns(X.columns, self.drop_blocks, self.blocks)
        if not self.features_:
            raise ValueError("no feature column of models.BLOCKS in X")
        inner, hold = self.holdout(X["week"])
        if not inner.any():  # a window shorter than the holdout: no early stopping
            inner, hold = np.ones(len(y), bool), np.zeros(len(y), bool)
        self.init_ = initial_score(y[inner], self.objective)
        params = self._params()
        # One binned dataset; the early-stopping fit uses subsets of it, so bins are built once.
        data = lgb.Dataset(design(X, self.features_), y - self.init_, params=params)
        train_params = params.copy()
        if self.objective == "qlike":
            train_params |= {"objective": _qlike_objective, "metric": "None"}
            feval = _qlike_metric
        else:
            train_params |= {"objective": "regression", "metric": "l2"}
            feval = None
        self.n_trees_ = self.max_trees
        if hold.any():
            stopper = lgb.train(
                train_params,
                data.subset(np.flatnonzero(inner).tolist()),
                num_boost_round=self.max_trees,
                valid_sets=[data.subset(np.flatnonzero(hold).tolist())],
                feval=feval,
                callbacks=[lgb.early_stopping(self.early_stopping, verbose=False)],
            )
            self.n_trees_ = stopper.best_iteration or self.max_trees
        self.booster_ = lgb.train(train_params, data, num_boost_round=self.n_trees_)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """The log forecast per row: the mean log variance (l2) or the log variance (qlike)."""
        check_is_fitted(self, "booster_")
        raw = self.booster_.predict(design(X, self.features_), raw_score=True)
        return np.asarray(raw, float) + self.init_
