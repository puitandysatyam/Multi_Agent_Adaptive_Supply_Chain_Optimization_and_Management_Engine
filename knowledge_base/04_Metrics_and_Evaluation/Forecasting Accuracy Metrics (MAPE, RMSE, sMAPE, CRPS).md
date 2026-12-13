---
title: Forecasting Accuracy Metrics (MAPE, RMSE, sMAPE, CRPS)
tags: [metrics, forecasting, accuracy, mape, rmse, crps]
type: metric
---

# Forecasting Accuracy Metrics (MAPE, RMSE, sMAPE, CRPS)

Quantifies point and probabilistic prediction quality in demand planning.

## Mathematical Definitions
1. **Mean Absolute Percentage Error (MAPE)**:
   $$\text{MAPE} = \frac{100\%}{n} \sum_{t=1}^n \left| \frac{y_t - \hat{y}_t}{y_t} \right|$$
2. **Root Mean Square Error (RMSE)**:
   $$\text{RMSE} = \sqrt{\frac{1}{n} \sum_{t=1}^n (y_t - \hat{y}_t)^2}$$
3. **Symmetric MAPE (sMAPE)**:
   $$\text{sMAPE} = \frac{100\%}{n} \sum_{t=1}^n \frac{|y_t - \hat{y}_t|}{(|y_t| + |\hat{y}_t|) / 2}$$
4. **Continuous Ranked Probability Score (CRPS)** (Probabilistic):
   $$\text{CRPS}(F, y) = \int_{-\infty}^\infty \left( F(z) - \mathbf{1}_{\{z \ge y\}} \right)^2 dz$$
5. **Prediction Interval Coverage**: Percentage of actual observations falling within forecasted quantile bands (e.g., 95% interval).

---
## Connected Agents & Papers
- **Agents**: [[Demand Forecasting Agent]]
- **Benchmark Leader**: [[Paper - MARIOD Multi-Agent Reinforcement Learning (Yang et al. 2025)]] (MAPE: 15.6%, CRPS: 71.2)
