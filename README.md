# AI-Powered Demand Forecasting & Just-In-Time Replenishment

A proof-of-concept architecture and working prototype that forecasts category demand at the **region-week** level using weather and economic signals, and converts that forecast directly into a shelf-ready order recommendation for independent retailers in a hardware/home-improvement cooperative.

## Overview

Independent retailers carry inventory risk on both sides:

- **Stockouts** on fast-moving seasonal categories (snow removal, lawn & garden).
- **Overstock** on categories tied to slower macro cycles (building materials, HVAC).

Today's replenishment logic is largely reactive — driven by trailing sell-through rather than what's about to happen in a member's trade area. This POC demonstrates a **category-region-week demand model** that ingests weather and economic indicators alongside sales history, then feeds a **just-in-time (JIT) recommendation engine** that tells buyers what to order, how much, and how urgently — before the shelf goes empty or the truck arrives too early.

## Results

- **Forecasting model:** LightGBM trained and backtested on category-region-week history, achieving **9.3% WAPE** on a 12-week holdout in the synthetic POC dataset.
- **Recommendation engine:** Translates forecasts into order quantities, safety stock, and an urgency flag (**Order Now / Order Soon / Monitor**) per category-region.
- **Governed data architecture:** Extends an existing lakehouse pattern rather than standing up a parallel stack.

## Why this problem

- **Volatility** — Weather-driven categories have narrow, high-stakes selling windows. A member who is under-stocked loses the sale permanently, not just delays it.
- **Economic sensitivity** — Regional unemployment trend and consumer confidence shift discretionary categories (paint, power equipment) in ways trailing sales data reacts to only after the fact.
- **Scale** — A regional forecast that beats trailing-average ordering by even 5–10 points of WAPE compounds across thousands of member stores and SKUs into material working-capital and fill-rate improvement.

## Data sources

The POC uses synthetic data calibrated to realistic seasonal and macro relationships so the pipeline, model, and recommendation logic can be demonstrated end-to-end.

| Signal | POC source | Production-grade source |
| --- | --- | --- |
| POS / sell-through | Synthetic, calibrated to category seasonality | Member POS feed / distribution center shipments |
| Inventory position | Synthetic on-hand + in-transit | Member store inventory systems, DC inventory |
| Weather | Synthetic temp/precip/snowfall proxies | NOAA/NWS API (historical + 10-day forecast), degree-day calcs |
| Economic indicators | Synthetic unemployment / confidence trend | BLS regional data, FRED, Conference Board LEI |
| Store / region attributes | Region climate profile | Member roster: store size, format, trade area, service lines |

## Architecture

A five-tier flow, governed end to end:

1. **Data sources** — Weather, economic, and member POS/inventory data land in a governed lakehouse (bronze/silver/gold, Unity Catalog).
2. **Governed lakehouse** — Category-region-week features are engineered: growing/heating degree days, regional economic trend, calendar seasonality.
3. **Forecasting model** — A global LightGBM model forecasts unit demand per category-region-week, with region and category as learned categorical signals so the model shares patterns across similar geographies.
4. **Replenishment engine** — Forecasted demand over the vendor lead time, less current inventory position, plus a safety-stock buffer sized off backtest forecast error, becomes a recommended order quantity and urgency flag.
5. **Retailer delivery** — Buyers see recommendations in a portal or API feed, with the option to accept, adjust, or override — always a human decision, never an autonomous order.

A **governance layer** spans all five tiers: Unity Catalog lineage and access control, a model registry with drift/PSI monitoring, and human-in-the-loop review.

## Model approach

- **Algorithm:** LightGBM gradient-boosted trees.
- **Training window:** 144 weeks of category-region-week history.
- **Backtest:** Trailing 12 weeks held out from training.
- **Accuracy:** 9.3% WAPE, 13.6 units/week MAE on the holdout.
- **Top demand drivers:** Regional precipitation, consumer confidence, and temperature — alongside category and seasonality — validating that the economic signal carries real predictive weight, not just weather.

### Next steps for production

- Hierarchical reconciliation (top-down region totals reconciled with category-region detail).
- A proper time-series backtest (rolling-origin, not a single holdout) before any production commitment.
- A construction-cycle signal (housing permits, starts, Architecture Billings Index) for building-materials and HVAC categories once member-specific trade-area data is available.

## JIT replenishment recommendation engine

The engine is intentionally simple and auditable — every recommended order quantity can be traced back to a forecast, a lead time, an inventory position, and a safety-stock calculation.

- **Recommended order** = (forecasted demand over the category's vendor lead time + safety stock) − current inventory position.
- **Safety stock** is sized from each category's backtest forecast error (95% service-level buffer), so noisier categories (e.g. weather-driven) automatically carry a larger buffer than stable ones.
- **Urgency flag** is driven by weeks-of-supply relative to lead time:
  - **Order Now** — highest priority
  - **Order Soon** — schedule this week
  - **Monitor** — no action required

## Governance

- **Traceability** — Every forecast and recommendation is traceable to its inputs via Unity Catalog lineage.
- **Monitoring** — Model performance (WAPE, PSI drift) is monitored continuously, with automatic flags when a category-region's error exceeds threshold. Aligned to NIST AI RMF.
- **Human-in-the-loop** — Recommendations are decision support, not autonomous ordering. Buyers retain override authority, which is both a trust-building rollout strategy and a control point for model risk.

## POC-to-production roadmap

| Phase | Scope | Exit criteria |
| --- | --- | --- |
| **Phase 1: Pilot** | 1–2 categories, 25–50 pilot member stores, real POS + public weather/economic data | Model beats current trailing-average ordering on WAPE and fill rate |
| **Phase 2: Expand** | Full category set, regional rollout, buyer portal integration, override tracking | Buyer adoption and override rate stabilizes; governance monitoring in place |
| **Phase 3: Scale** | All member stores, SKU-level drill-down within category-region forecasts, automated PO drafting (human-approved) | Measurable working-capital and stockout reduction at member-network scale |

## Running the POC

Requires Python 3.10+.

```bash
pip install -r requirements.txt
python -m src.run_poc
```

The pipeline runs end-to-end in under a minute:

1. **Generate** — synthetic category-region-week panel (6 categories, 5 regions, 156 weeks). Snow-belt categories are omitted from warm regions rather than modeled at zero.
2. **Feature-engineer** — heating/cooling degree days, 1w/4w/52w lag features, 4-week rolling mean, region + category as categoricals.
3. **Train + backtest** — global LightGBM with early stopping, holdout on the trailing 12 weeks.
4. **Recommend** — per-category vendor lead times, synthetic on-hand inventory, 95%-service-level safety stock sized from in-sample residual std, urgency flag from weeks-of-supply vs. lead time.

### Outputs

Written to `outputs/`:

- `metrics.json` — WAPE, MAE, per-category WAPE, training/holdout row counts, best boosting iteration.
- `forecasts.csv` — per-series holdout forecast vs. actual.
- `feature_importance.csv` — gain and split importance for every feature.
- `recommendations.csv` — one row per (category, region) with lead time, forecast over lead time, on-hand, weeks-of-supply, safety stock, recommended order quantity, and urgency flag.

### Reference run

A recent local run produced:

- **WAPE 8.29%** on the 12-week holdout (target: ≤10%).
- **MAE 3.39 units/week.**
- Per-category WAPE ranged from **7.2% (building_materials)** to **10.0% (lawn_garden)**.
- Top external drivers by gain: `precip_in`, `avg_temp_f`, `consumer_confidence`, `snowfall_in`, `unemployment_pct` — ranked immediately after the lag/seasonal features, confirming the weather and economic signals carry real predictive weight.

## Repository layout

```
├── src/
│   ├── generate_data.py   # Synthetic panel generator
│   ├── features.py        # Feature engineering
│   ├── train.py           # LightGBM training + backtest
│   ├── recommend.py       # JIT recommendation engine
│   └── run_poc.py         # End-to-end orchestrator
├── data/                  # Generated panel (gitignored)
├── outputs/               # Metrics, forecasts, recommendations (gitignored)
├── requirements.txt
└── README.md
```
