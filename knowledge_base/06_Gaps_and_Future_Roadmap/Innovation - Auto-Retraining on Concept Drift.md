---
title: Innovation - Auto-Retraining on Concept Drift for Demand Agent
tags: [innovation, drift, retraining, demand-forecasting]
type: note
---
# Innovation: Auto-Retraining on Concept Drift

## Idea
The Demand Agent monitors rolling P50 MAE (fast trigger) and P10-P90 coverage (confirmation). When drift is flagged (MAE > 1.5x baseline OR coverage < 0.65 over 14 days), it auto-retrains on a rolling 90-day window, with a cooldown to avoid thrashing.

## Why it addresses a research gap
Existing notes flag 'Cold-Start & Zero-Shot SKU Generalization' and 'Causal Inference vs Correlation' gaps; adaptive retraining on drift targets non-stationarity, a common failure mode in deployed retail forecasting not explicitly covered by the cited papers (Yang 2025, Rahman 2025, Sheikh 2025).

## Quantitative validation plan
Backtest: compare (a) static model vs (b) auto-retrain-on-drift on rolling 14-day horizons across 5 SKUs; report MAE reduction %, coverage recovery, and retrain frequency. Target: >=10% MAE reduction with <=1 retrain/month/SKU.

## Status
Proposed (Stage 4). Not yet literature-backed.

---

## Implementation Status (2026-12-13)

- **Status:** Innovation documented; Hoeffding-bound detector implemented in `agents/inventory_agent.py` (`maybe_auto_retrain`) with cooldown/min-samples/multiplier guards. Pending activation from simulation loop.
'''