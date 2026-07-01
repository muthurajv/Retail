"""Synthetic category-region-week demand data with weather and economic signals.

Produces a panel of (category, region, week) rows with:
- Weather drivers: avg_temp_f, precip_in, snowfall_in
- Economic drivers: unemployment_pct, consumer_confidence
- Target: units_sold

The generating process is deliberately structured so that a well-fit model
should recover ~sub-10% WAPE on a holdout, matching the design-doc claim.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CATEGORIES = [
    "snow_ice",
    "lawn_garden",
    "paint",
    "power_equipment",
    "building_materials",
    "hvac",
]

REGIONS = ["northeast", "southeast", "midwest", "southwest", "west"]

# Region climate profile: baseline temp, seasonal amplitude, snow potential, precip baseline.
REGION_CLIMATE = {
    "northeast":  {"temp_base": 52, "temp_amp": 25, "snow_potential": 4.5, "precip_base": 1.1},
    "southeast":  {"temp_base": 68, "temp_amp": 15, "snow_potential": 0.0, "precip_base": 1.4},
    "midwest":    {"temp_base": 50, "temp_amp": 28, "snow_potential": 5.0, "precip_base": 0.9},
    "southwest":  {"temp_base": 72, "temp_amp": 18, "snow_potential": 0.0, "precip_base": 0.3},
    "west":       {"temp_base": 60, "temp_amp": 12, "snow_potential": 0.5, "precip_base": 0.6},
}

# Per-category base demand and seasonality/sensitivity coefficients.
# season_offset in weeks: 0 = winter peak, 26 = summer peak, 13 = spring peak.
# dual_season: True for HVAC (winter + summer double peak).
CATEGORY_MODEL = {
    "snow_ice": {
        "base": 30, "season_amp": 0.9, "season_offset": 0, "dual_season": False,
        "snow_coef": 3.5, "temp_coef": 0.0, "confidence_coef": 0.0, "unemp_coef": 0.0,
        "regional_scale": {"northeast": 1.2, "midwest": 1.4, "west": 0.4, "southeast": 0.0, "southwest": 0.0},
    },
    "lawn_garden": {
        "base": 55, "season_amp": 0.85, "season_offset": 26, "dual_season": False,
        "snow_coef": 0.0, "temp_coef": 0.02, "confidence_coef": 0.10, "unemp_coef": -0.02,
        "regional_scale": {"northeast": 1.0, "midwest": 1.1, "west": 1.0, "southeast": 1.2, "southwest": 0.9},
    },
    "paint": {
        "base": 42, "season_amp": 0.35, "season_offset": 18, "dual_season": False,
        "snow_coef": 0.0, "temp_coef": 0.005, "confidence_coef": 0.25, "unemp_coef": -0.05,
        "regional_scale": {"northeast": 1.0, "midwest": 1.0, "west": 1.1, "southeast": 1.05, "southwest": 1.0},
    },
    "power_equipment": {
        "base": 28, "season_amp": 0.55, "season_offset": 22, "dual_season": False,
        "snow_coef": 0.4, "temp_coef": 0.01, "confidence_coef": 0.30, "unemp_coef": -0.06,
        "regional_scale": {"northeast": 1.0, "midwest": 1.1, "west": 1.0, "southeast": 1.1, "southwest": 1.0},
    },
    "building_materials": {
        "base": 85, "season_amp": 0.25, "season_offset": 24, "dual_season": False,
        "snow_coef": 0.0, "temp_coef": 0.003, "confidence_coef": 0.18, "unemp_coef": -0.08,
        "regional_scale": {"northeast": 1.0, "midwest": 1.0, "west": 1.15, "southeast": 1.1, "southwest": 1.05},
    },
    "hvac": {
        "base": 48, "season_amp": 0.45, "season_offset": 26, "dual_season": True,
        "snow_coef": 0.0, "temp_coef": 0.0, "confidence_coef": 0.12, "unemp_coef": -0.03,
        "regional_scale": {"northeast": 1.0, "midwest": 1.05, "west": 0.9, "southeast": 1.2, "southwest": 1.25},
        "hdd_coef": 0.012,
        "cdd_coef": 0.015,
    },
}

# National economic trajectory over 156 weeks: mild slow-cycle drift.
def _economic_series(n_weeks: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    t = np.arange(n_weeks)
    # A slow 3-year cycle, plus a small random walk.
    unemployment = 5.0 + 0.6 * np.sin(2 * np.pi * t / 156) + 0.05 * np.cumsum(rng.normal(0, 0.05, n_weeks))
    confidence = 100 + 12 * np.cos(2 * np.pi * t / 156) + 0.3 * np.cumsum(rng.normal(0, 0.1, n_weeks))
    return unemployment, confidence


def _weather_series(region: str, n_weeks: int, rng: np.random.Generator) -> pd.DataFrame:
    clim = REGION_CLIMATE[region]
    t = np.arange(n_weeks)
    week_of_year = t % 52
    # Peak warmth around week 28 (mid-July); cosine centered so mid-July = 1.
    seasonal = np.cos(2 * np.pi * (week_of_year - 28) / 52)
    avg_temp = clim["temp_base"] + clim["temp_amp"] * seasonal + rng.normal(0, 3, n_weeks)
    precip = np.maximum(0.0, clim["precip_base"] + rng.normal(0, 0.5, n_weeks))
    # Snow bell around week 2 (early Feb) with clamped tails.
    snow_bell = np.maximum(0.0, np.cos(2 * np.pi * (week_of_year - 2) / 52) - 0.5) * 2
    snowfall = clim["snow_potential"] * snow_bell + rng.normal(0, 0.3, n_weeks)
    snowfall = np.maximum(0.0, snowfall)
    return pd.DataFrame({
        "avg_temp_f": avg_temp,
        "precip_in": precip,
        "snowfall_in": snowfall,
    })


def _category_seasonal(week_of_year: np.ndarray, model: dict) -> np.ndarray:
    if model["dual_season"]:
        # Two peaks (summer + winter): squared cosine at double frequency.
        return 1 + model["season_amp"] * np.cos(2 * np.pi * (week_of_year - 26) / 26)
    return 1 + model["season_amp"] * np.cos(2 * np.pi * (week_of_year - model["season_offset"]) / 52)


def _hdd_cdd(avg_temp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    hdd = np.maximum(0.0, 65 - avg_temp)
    cdd = np.maximum(0.0, avg_temp - 65)
    return hdd, cdd


def generate(n_weeks: int = 156, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    unemployment, confidence = _economic_series(n_weeks, rng)
    weeks = np.arange(n_weeks)
    week_of_year = weeks % 52

    rows: list[pd.DataFrame] = []
    for region in REGIONS:
        wx = _weather_series(region, n_weeks, rng)
        hdd, cdd = _hdd_cdd(wx["avg_temp_f"].to_numpy())
        for category in CATEGORIES:
            model = CATEGORY_MODEL[category]
            regional_scale = model["regional_scale"].get(region, 1.0)
            if regional_scale == 0.0:
                continue  # e.g. snow_ice in southeast — omit series entirely
            season = _category_seasonal(week_of_year, model)
            weather_effect = (
                model["snow_coef"] * wx["snowfall_in"].to_numpy()
                + model["temp_coef"] * cdd
            )
            if category == "hvac":
                weather_effect = model["hdd_coef"] * hdd + model["cdd_coef"] * cdd
            econ_effect = (
                model["confidence_coef"] * (confidence - 100) / 10
                + model["unemp_coef"] * (unemployment - 5)
            )
            demand = (
                model["base"]
                * regional_scale
                * season
                * (1 + 0.05 * econ_effect)
                + weather_effect
            )
            # Multiplicative noise ~8% keeps a well-fit model under 10% WAPE.
            noise = rng.normal(0, 0.08, n_weeks) * demand
            units = np.maximum(0.0, demand + noise).round().astype(int)
            rows.append(pd.DataFrame({
                "week": weeks,
                "week_of_year": week_of_year,
                "region": region,
                "category": category,
                "avg_temp_f": wx["avg_temp_f"].to_numpy(),
                "precip_in": wx["precip_in"].to_numpy(),
                "snowfall_in": wx["snowfall_in"].to_numpy(),
                "unemployment_pct": unemployment,
                "consumer_confidence": confidence,
                "units_sold": units,
            }))
    return pd.concat(rows, ignore_index=True).sort_values(["category", "region", "week"]).reset_index(drop=True)


if __name__ == "__main__":
    import sys
    from pathlib import Path
    out = Path(__file__).resolve().parents[1] / "data" / "panel.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df = generate()
    df.to_csv(out, index=False)
    print(f"Wrote {len(df):,} rows to {out}", file=sys.stderr)
