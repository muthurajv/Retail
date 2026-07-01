"""JIT replenishment recommendation engine.

Turns forecasts + inventory state into an order recommendation per (category, region),
with a three-tier urgency flag driven by weeks-of-supply vs. vendor lead time.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Vendor lead time (weeks) per category. Reflects the design-doc premise that
# building_materials and hvac carry the longest lead times.
LEAD_TIME_WEEKS = {
    "snow_ice": 3,
    "lawn_garden": 4,
    "paint": 3,
    "power_equipment": 5,
    "building_materials": 4,
    "hvac": 6,
}

# 95% service level -> z-score for safety-stock buffer.
SERVICE_LEVEL_Z = 1.645


def build_current_inventory(
    panel: pd.DataFrame,
    coverage_weeks: float = 2.5,
    variability: float = 0.35,
    seed: int = 7,
) -> pd.DataFrame:
    """Synthetic current-inventory position per (category, region).

    Anchor on average weekly demand so recommendations are realistic in scale.
    """
    rng = np.random.default_rng(seed)
    avg = (
        panel.groupby(["category", "region"], observed=True)["units_sold"]
        .mean()
        .reset_index(name="avg_weekly_demand")
    )
    jitter = rng.uniform(1 - variability, 1 + variability, len(avg))
    avg["on_hand_units"] = np.maximum(0, (avg["avg_weekly_demand"] * coverage_weeks * jitter)).round().astype(int)
    return avg[["category", "region", "on_hand_units"]]


def _forecast_at_cutoff(
    panel: pd.DataFrame,
    predictions: pd.DataFrame,
    cutoff_week: int,
    horizon_by_category: dict[str, int],
) -> pd.DataFrame:
    """Sum the next N forecasted weeks per (category, region), N = category lead time.

    Uses the backtest forecasts for weeks >= cutoff_week. If a series has fewer
    forecast weeks than its lead time (short holdout), falls back to the average
    of what is available.
    """
    rows = []
    for (category, region), grp in predictions.groupby(["category", "region"], observed=True):
        horizon = horizon_by_category[category]
        window = grp.sort_values("week").head(horizon)
        if len(window) == 0:
            continue
        # Scale up if we have fewer weeks than lead time — extrapolate at the mean.
        mean_weekly = window["forecast"].mean()
        demand_over_leadtime = mean_weekly * horizon
        rows.append({
            "category": category,
            "region": region,
            "lead_time_weeks": horizon,
            "forecast_mean_weekly": mean_weekly,
            "demand_over_leadtime": demand_over_leadtime,
        })
    return pd.DataFrame(rows)


def recommend(
    panel: pd.DataFrame,
    predictions: pd.DataFrame,
    per_series_error_std: pd.DataFrame,
    inventory: pd.DataFrame | None = None,
) -> pd.DataFrame:
    if inventory is None:
        inventory = build_current_inventory(panel)

    cutoff_week = int(predictions["week"].min())
    horizon = _forecast_at_cutoff(panel, predictions, cutoff_week, LEAD_TIME_WEEKS)

    out = (
        horizon.merge(inventory, on=["category", "region"], how="left")
               .merge(per_series_error_std, on=["category", "region"], how="left")
    )
    out["residual_std"] = out["residual_std"].fillna(out["residual_std"].median())

    # Safety stock scales with sqrt(lead_time) — classic Newsvendor buffer.
    out["safety_stock"] = (
        SERVICE_LEVEL_Z * out["residual_std"] * np.sqrt(out["lead_time_weeks"])
    ).round().astype(int)

    out["order_up_to"] = (out["demand_over_leadtime"] + out["safety_stock"]).round().astype(int)
    out["recommended_order"] = np.maximum(0, out["order_up_to"] - out["on_hand_units"]).astype(int)

    # Weeks of supply against the current forecast baseline.
    out["weeks_of_supply"] = np.where(
        out["forecast_mean_weekly"] > 0,
        out["on_hand_units"] / out["forecast_mean_weekly"],
        np.inf,
    )

    def _urgency(row) -> str:
        lt = row["lead_time_weeks"]
        wos = row["weeks_of_supply"]
        if wos < lt:
            return "Order Now"
        if wos < 1.5 * lt:
            return "Order Soon"
        return "Monitor"

    out["urgency"] = out.apply(_urgency, axis=1)

    cols = [
        "category", "region", "lead_time_weeks",
        "forecast_mean_weekly", "demand_over_leadtime",
        "on_hand_units", "weeks_of_supply",
        "residual_std", "safety_stock",
        "order_up_to", "recommended_order", "urgency",
    ]
    return out[cols].sort_values(["urgency", "category", "region"]).reset_index(drop=True)
