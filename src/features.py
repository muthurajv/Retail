"""Feature engineering for the category-region-week panel."""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_COLS = [
    "week_of_year",
    "avg_temp_f",
    "precip_in",
    "snowfall_in",
    "unemployment_pct",
    "consumer_confidence",
    "hdd",
    "cdd",
    "units_lag_1",
    "units_lag_4",
    "units_lag_52",
    "units_roll4_mean",
]
CATEGORICAL_COLS = ["region", "category"]
TARGET = "units_sold"


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["category", "region", "week"]).copy()
    df["hdd"] = np.maximum(0.0, 65 - df["avg_temp_f"])
    df["cdd"] = np.maximum(0.0, df["avg_temp_f"] - 65)
    grp = df.groupby(["category", "region"], observed=True)[TARGET]
    df["units_lag_1"] = grp.shift(1)
    df["units_lag_4"] = grp.shift(4)
    df["units_lag_52"] = grp.shift(52)
    df["units_roll4_mean"] = grp.transform(lambda s: s.shift(1).rolling(4).mean())
    for c in CATEGORICAL_COLS:
        df[c] = df[c].astype("category")
    return df
