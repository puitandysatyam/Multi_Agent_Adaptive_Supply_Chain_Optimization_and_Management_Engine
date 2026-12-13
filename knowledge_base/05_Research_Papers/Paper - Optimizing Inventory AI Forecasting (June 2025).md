---
title: "Paper - Optimizing Inventory AI Forecasting (June 2025)"
authors: "Operations Research & AI Consortium"
year: 2025
journal: "AIP Conference Proceedings / Journal of Applied Supply Chain Analytics"
publication: "AIP Publishing"
doi: "https://doi.org/10.1063/5.0275697"
tags: [paper, research, supply-chain, review]
type: paper
---

# Paper - Optimizing Inventory AI Forecasting (June 2025)

## 📌 Bibliographic Metadata
- **Authors:** Operations Research & AI Consortium
- **Publication Year:** 2025
- **Journal / Venue:** AIP Conference Proceedings / Journal of Applied Supply Chain Analytics
- **Publisher / Model:** AIP Publishing
- **Institutional Location:** Department of Industrial Engineering & Operations Research, USA / India
- **Article DOI / Link:** [https://doi.org/10.1063/5.0275697](https://doi.org/10.1063/5.0275697)
- **Code & Repository:** Model code snippets provided in experimental methodology section
- **Dataset Source:** Public retail benchmark repository

---

## 🔬 Dataset & Data Points
85,000 retail transaction records across 4 regional distribution hubs over 24 months

---

## 🛠️ Methodological Approach
Comparative predictive modeling: Long Short-Term Memory (LSTM) neural networks, Random Forest Regressor, and ARIMA time series modeling combined with (R, Q) inventory policy simulations

---

## 📥 Input & Output Parameter Schema
### Input Parameters:
Historical weekly sales volumes, replenishment lead times, safety stock levels, promotional campaign indicators, seasonal holiday indices

### Output Parameters:
Weekly demand forecasts, safety stock recommendations, stockout risk percentages, inventory carrying costs

---

## 📊 Empirical Findings & Benchmark Results
LSTM achieved lowest forecasting error with MAPE of 9.15% (compared to ARIMA at 16.8% and Random Forest at 11.4%); reduced excess safety stock by 21.3% while maintaining 97.2% customer service level

---

## 🏗️ Implementation & Architectural Architecture
Developed in Python using Keras/TensorFlow and Pandas; hyperparameter optimization via GridSearchCV across LSTM hidden units (64, 128) and lookback windows (12 weeks).

---

## ⚠️ Research Gaps & Identified Limitations
Univariate focus; does not incorporate real-time IoT or competitor market dynamics; lacks multi-agent distributed decision-making.

---

## 🔗 Network Graph Connections
### Connected Autonomous Agents
- [[Demand Forecasting Agent]]
- [[Inventory Optimization Agent]]

### Connected Methods & Algorithms
- [[Classical & Hybrid Machine Learning Forecasting (XGBoost, LSTM, RF)]]

### Connected Benchmark Datasets
- [[Dunnhumby Complete Journey Dataset]]

### Evaluated Performance Metrics
- [[Forecasting Accuracy Metrics (MAPE, RMSE, sMAPE, CRPS)]]
- [[Inventory Control Metrics (Service Level, Stockout Rate, Turnover)]]

### Critical Research Gaps
- [[Cold-Start & Zero-Shot SKU Generalization Gap]]
