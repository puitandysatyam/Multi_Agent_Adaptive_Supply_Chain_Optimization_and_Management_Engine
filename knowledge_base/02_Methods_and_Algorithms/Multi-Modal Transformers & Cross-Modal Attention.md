---
title: Multi-Modal Transformers & Cross-Modal Attention
tags: [method, transformer, attention, sequence-modeling, multi-modal]
type: method
---

# Multi-Modal Transformers & Cross-Modal Attention

Multi-Modal Transformers process heterogeneous sequential signals—integrating numerical point-of-sale time series, categorical promotional calendars, and continuous IoT sensor telemetry into unified predictive embeddings.

## Cross-Modal Attention Formulation
Unlike standard self-attention, cross-modal attention projects intermediate representations $H_i$ against external feature stream $X_j^m$ for modality $m$:

$$A_{i,j}^m = \text{softmax}\left(\frac{(W_Q^m H_i)(W_K^m X_j^m)^T}{\sqrt{d_k}}\right) W_V^m X_j^m$$

Where:
- $W_Q^m, W_K^m, W_V^m$ are learnable projection matrices for query, key, and value vectors of modality $m$.
- $d_k$ is the scaling key dimension ($d_{\text{model}} = 512, 8 \text{ heads}$).

## Empirical Advantages
In empirical benchmarks on retail datasets, cross-modal attention yielded a **15.1% accuracy gain** over baseline self-attention and reduced forecasting MAPE to **15.6%**, outperforming Temporal Fusion Transformers (TFT, 17.2%) and DeepAR (19.8%).

---
## Connected Nodes
- **Agents**: [[Demand Forecasting Agent]]
- **Related Methods**: [[Classical & Hybrid Machine Learning Forecasting (XGBoost, LSTM, RF)]]
- **Datasets**: [[Dunnhumby Complete Journey Dataset]], [[Corporación Favorita Grocery Dataset]]
- **Key Papers**:
  - [[Paper - MARIOD Multi-Agent Reinforcement Learning (Yang et al. 2025)]]
