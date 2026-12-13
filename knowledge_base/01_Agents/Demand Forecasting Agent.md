---
title: Demand Forecasting Agent
tags: [agent, demand-forecasting, transformers, attention, multi-modal]
type: agent
---

# Demand Forecasting Agent

The **Demand Forecasting Agent** is the predictive sensory organ of the adaptive supply chain engine. It transforms raw, non-stationary market signals, IoT telemetry, promotional schedules, and historical point-of-sale records into multi-horizon probabilistic demand forecasts.

## Core Responsibilities
- Ingest heterogeneous data streams: historical sales series ($D_i^t$), promotional features ($P_i^t$), IoT/sensor readings ($E_i^t$), and competitor signals ($C_i^t$).
- Dynamic feature weighting using [[Multi-Modal Transformers & Cross-Modal Attention]].
- Generate point estimates ($\hat{y}_{t+1:t+h}$) and prediction intervals (quantiles) for downstream risk-aware decision making.
- Receive closed-loop policy gradient signals from the [[Inventory Optimization Agent]] to align predictive loss with financial inventory risks.

## Mathematical Formulation
The sequence mapping is defined as:
$$\hat{y}_{t+1:t+h} = f_{\theta_f}(X_{t-w:t}, C_t)$$

Where the multi-modal transformer weights each modality $m$ through cross-modal attention:
$$A_{i,j}^m = \text{softmax}\left(\frac{(W_Q^m H_i)(W_K^m X_j^m)^T}{\sqrt{d_k}}\right) W_V^m X_j^m$$

## Inter-Agent Connections
```mermaid
graph LR
    DemandAgent["Demand Forecasting Agent"]
    DemandAgent -->|Demand Distribution| InvAgent["Inventory Optimization Agent"]
    DemandAgent -->|Volume Requirements| ProcureAgent["Procurement & Sourcing Agent"]
    DemandAgent -->|Price Elasticity Curves| PriceAgent["Pricing & Revenue Management Agent"]
    RiskAgent["Supply Chain Risk Agent"] -->|Disruption Indicators| DemandAgent
    MfgAgent["Manufacturing & Scheduling Agent"] <--|Capacity Limits| DemandAgent
```

- **[[Inventory Optimization Agent]]**: Consumes probabilistic quantiles to set safety stocks and replenishment reorder points.
- **[[Procurement & Sourcing Agent]]**: Anticipates aggregate raw material procurement needs across extended planning horizons.
- **[[Pricing & Revenue Management Agent]]**: Coordinates dynamic price adjustments to shape and dampen demand peaks.
- **[[Supply Chain Risk & Resilience Agent]]**: Ingests early-warning disruption signals from news/social sentiment to adjust sales forecasts.

---
## Connected Nodes
- **Methods**: [[Multi-Modal Transformers & Cross-Modal Attention]], [[Classical & Hybrid Machine Learning Forecasting (XGBoost, LSTM, RF)]]
- **Datasets**: [[Dunnhumby Complete Journey Dataset]], [[Corporación Favorita Grocery Dataset]], [[UCI Online Retail Dataset]]
- **Metrics**: [[Forecasting Accuracy Metrics (MAPE, RMSE, sMAPE, CRPS)]]
- **Key Papers**:
  - [[Paper - MARIOD Multi-Agent Reinforcement Learning (Yang et al. 2025)]]
  - [[Paper - Hybrid ML Demand Forecasting (Sheikh et al. 2025)]]
  - [[Paper - Systematic Review E-Commerce Forecasting (Rahman et al. 2025)]]
  - [[Paper - Optimizing Inventory AI Forecasting (June 2025)]]
  - [[Paper - Unlocking Accurate Demand Predictive Analytics (2023)]]
- **Research Gaps**: [[Synthetic Sensor Data & Hardware Validation Gap]], [[Cold-Start & Zero-Shot SKU Generalization Gap]], [[Causal Inference vs Correlation in Supply Chains Gap]]
