"""End-to-end POC orchestrator: data -> features -> model -> recommendations."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .features import add_features
from .generate_data import generate
from .recommend import recommend
from .train import train_and_backtest


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    data_dir = root / "data"
    out_dir = root / "outputs"
    data_dir.mkdir(exist_ok=True)
    out_dir.mkdir(exist_ok=True)

    print("[1/4] Generating synthetic panel...")
    panel = generate()
    panel.to_csv(data_dir / "panel.csv", index=False)
    print(f"      -> {len(panel):,} rows, {panel['category'].nunique()} categories, "
          f"{panel['region'].nunique()} regions, {panel['week'].nunique()} weeks")

    print("[2/4] Engineering features...")
    featured = add_features(panel)

    print("[3/4] Training LightGBM + backtesting on 12-week holdout...")
    result = train_and_backtest(featured)
    metrics = result.metrics
    print(f"      WAPE:  {metrics['wape'] * 100:.2f}%")
    print(f"      MAE:   {metrics['mae']:.2f} units/week")
    print(f"      Best iter: {metrics['best_iteration']}")
    print("      WAPE by category:")
    for cat, w in sorted(metrics["wape_by_category"].items(), key=lambda x: -x[1]):
        print(f"        {cat:<20s} {w * 100:.2f}%")
    print("      Top 5 features by gain:")
    for _, row in result.feature_importance.head(5).iterrows():
        print(f"        {row['feature']:<24s} gain={row['gain']:.0f}")

    print("[4/4] Building JIT recommendations...")
    recs = recommend(panel, result.predictions, result.per_series_error_std)
    urgency_counts = recs["urgency"].value_counts().to_dict()
    print(f"      Recommendation urgency mix: {urgency_counts}")

    # Persist artifacts.
    result.predictions.to_csv(out_dir / "forecasts.csv", index=False)
    result.feature_importance.to_csv(out_dir / "feature_importance.csv", index=False)
    recs.to_csv(out_dir / "recommendations.csv", index=False)
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, default=float)

    print(f"\nArtifacts written to {out_dir}")


if __name__ == "__main__":
    main()
