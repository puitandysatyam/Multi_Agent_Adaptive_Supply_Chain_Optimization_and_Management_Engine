---
title: Classical & Hybrid Machine Learning Forecasting (XGBoost, LSTM, RF)
tags: [method, machine-learning, xgboost, lstm, random-forest, forecasting]
type: method
---

# Classical & Hybrid Machine Learning Forecasting (XGBoost, LSTM, RF)

Integrates gradient boosted regression trees (XGBoost), ensemble trees (Random Forest), and recurrent neural networks (LSTM) to capture both tabular feature interactions and temporal dependencies.

## Two-Tier Hybrid Pipeline
- **Tier 1 (Temporal Feature Extractor)**: Bi-LSTM or GRU extracts recurrent sequence representations.
- **Tier 2 (Gradient Boosting Regressor)**: Ingests LSTM hidden states concatenated with promotional depth and market sentiment scores into XGBoost.
- Delivers robust forecast accuracy (**MAPE 8.42%**, $R^2 = 0.941$), slashing the bullwhip effect by **24.5%**.

---
## Connected Nodes
- **Agents**: [[Demand Forecasting Agent]]
- **Key Papers**:
  - [[Paper - Hybrid ML Demand Forecasting (Sheikh et al. 2025)]]
  - [[Paper - Optimizing Inventory AI Forecasting (June 2025)]]
  - [[Paper - Unlocking Accurate Demand Predictive Analytics (2023)]]
