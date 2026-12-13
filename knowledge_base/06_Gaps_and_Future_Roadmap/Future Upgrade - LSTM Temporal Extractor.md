---
title: Future Upgrade - LSTM Temporal Extractor for Demand Agent
tags: [future, upgrade, lstm, demand-forecasting]
type: note
---
# Future Upgrade: LSTM Temporal Extractor

## Idea
Add a Bi-LSTM/GRU temporal feature extractor whose hidden states feed into the gradient booster (LightGBM) as additional features, per the two-tier hybrid pipeline in 'Classical & Hybrid Machine Learning Forecasting (XGBoost, LSTM, RF)' (MAPE 8.42%, R2 0.941).

## Why deferred
- Marginal gain on current UCI panel unproven; lag/rolling features already encode short-term memory.
- Added complexity/risk before Stage 4 agent loop is validated.
- Must be justified via the same comparison harness (step3_model_comparison.py) before adoption.

## Trigger to revisit
Residual autocorrelation or performance plateau in Stage 4 backtests that lags cannot fix.

## References
- Paper - Hybrid ML Demand Forecasting (Sheikh et al. 2025)
- Method - Classical & Hybrid Machine Learning Forecasting (XGBoost, LSTM, RF)
