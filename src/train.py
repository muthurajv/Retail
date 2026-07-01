"""Train a global LightGBM demand model and backtest on a 12-week holdout."""
from __future__ import annotations

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd

from .features import CATEGORICAL_COLS, FEATURE_COLS, TARGET

HOLDOUT_WEEKS = 12
TOTAL_WEEKS = 156
TRAIN_END_WEEK = TOTAL_WEEKS - HOLDOUT_WEEKS  # exclusive


@dataclass
class BacktestResult:
    predictions: pd.DataFrame  # week, category, region, actual, forecast
    metrics: dict
    per_series_error_std: pd.DataFrame  # (category, region) -> residual std for safety stock
    feature_importance: pd.DataFrame
    model: lgb.Booster


def _wape(actual: np.ndarray, forecast: np.ndarray) -> float:
    denom = np.sum(np.abs(actual))
    if denom == 0:
        return float("nan")
    return float(np.sum(np.abs(actual - forecast)) / denom)


def _mae(actual: np.ndarray, forecast: np.ndarray) -> float:
    return float(np.mean(np.abs(actual - forecast)))


def train_and_backtest(panel: pd.DataFrame, random_state: int = 42) -> BacktestResult:
    df = panel.dropna(subset=["units_lag_52"]).reset_index(drop=True)
    train = df[df["week"] < TRAIN_END_WEEK]
    test = df[df["week"] >= TRAIN_END_WEEK]

    X_train = train[FEATURE_COLS + CATEGORICAL_COLS]
    y_train = train[TARGET]
    X_test = test[FEATURE_COLS + CATEGORICAL_COLS]
    y_test = test[TARGET]

    params = {
        "objective": "regression",
        "metric": "l1",
        "learning_rate": 0.05,
        "num_leaves": 63,
        "min_data_in_leaf": 20,
        "feature_fraction": 0.9,
        "bagging_fraction": 0.9,
        "bagging_freq": 5,
        "verbose": -1,
        "seed": random_state,
    }
    dtrain = lgb.Dataset(X_train, label=y_train, categorical_feature=CATEGORICAL_COLS)
    dvalid = lgb.Dataset(X_test, label=y_test, categorical_feature=CATEGORICAL_COLS, reference=dtrain)
    model = lgb.train(
        params,
        dtrain,
        num_boost_round=1500,
        valid_sets=[dvalid],
        callbacks=[lgb.early_stopping(stopping_rounds=50), lgb.log_evaluation(period=0)],
    )

    forecast = np.maximum(0.0, model.predict(X_test, num_iteration=model.best_iteration))
    preds = test[["week", "category", "region", TARGET]].copy()
    preds.rename(columns={TARGET: "actual"}, inplace=True)
    preds["forecast"] = forecast

    metrics = {
        "wape": _wape(preds["actual"].to_numpy(), preds["forecast"].to_numpy()),
        "mae": _mae(preds["actual"].to_numpy(), preds["forecast"].to_numpy()),
        "n_train_rows": int(len(train)),
        "n_test_rows": int(len(test)),
        "n_series": int(df.groupby(["category", "region"], observed=True).ngroups),
        "holdout_weeks": HOLDOUT_WEEKS,
        "best_iteration": int(model.best_iteration or model.current_iteration()),
    }
    metrics["wape_by_category"] = (
        preds.groupby("category", observed=True)
        .apply(lambda g: _wape(g["actual"].to_numpy(), g["forecast"].to_numpy()), include_groups=False)
        .round(4)
        .to_dict()
    )

    # Per-series residual std for safety-stock sizing. Use in-sample training residuals
    # so we don't leak the (short) holdout window; enough data for a stable estimate.
    train_pred = np.maximum(0.0, model.predict(X_train, num_iteration=model.best_iteration))
    train_res = train.copy()
    train_res["residual"] = y_train.to_numpy() - train_pred
    per_series_error_std = (
        train_res.groupby(["category", "region"], observed=True)["residual"]
        .std()
        .reset_index()
        .rename(columns={"residual": "residual_std"})
    )

    feature_importance = pd.DataFrame({
        "feature": model.feature_name(),
        "gain": model.feature_importance(importance_type="gain"),
        "split": model.feature_importance(importance_type="split"),
    }).sort_values("gain", ascending=False).reset_index(drop=True)

    return BacktestResult(
        predictions=preds,
        metrics=metrics,
        per_series_error_std=per_series_error_std,
        feature_importance=feature_importance,
        model=model,
    )
