---
title: "Paper - Unlocking Accurate Demand Predictive Analytics (2023)"
authors: "R. K. Sharma, P. K. Singh"
year: 2023
journal: "International Journal of Information Technology and Management Information Systems (IJITMIS, Vol 14, Issue 2, pp. 48-57)"
publication: "IAEME Publication"
doi: "https://iaeme.com/Home/journal/IJITMIS?Volume=14&Issue=2"
tags: [paper, research, supply-chain, review]
type: paper
---

# Paper - Unlocking Accurate Demand Predictive Analytics (2023)

## 📌 Bibliographic Metadata
- **Authors:** R. K. Sharma, P. K. Singh
- **Publication Year:** 2023
- **Journal / Venue:** International Journal of Information Technology and Management Information Systems (IJITMIS, Vol 14, Issue 2, pp. 48-57)
- **Publisher / Model:** IAEME Publication
- **Institutional Location:** Department of Computer Science and Management Information Systems, New Delhi, India
- **Article DOI / Link:** [https://iaeme.com/Home/journal/IJITMIS?Volume=14&Issue=2](https://iaeme.com/Home/journal/IJITMIS?Volume=14&Issue=2)
- **Code & Repository:** Available on journal portal repository
- **Dataset Source:** Distributor sales ledger data from regional electronics supply chain

---

## 🔬 Dataset & Data Points
32,400 sales records from consumer electronics and packaged goods distributors

---

## 🛠️ Methodological Approach
Machine Learning-Driven Predictive Analytics: Extreme Gradient Boosting (XGBoost), Support Vector Regression (SVR), and Multiple Linear Regression (MLR)

---

## 📥 Input & Output Parameter Schema
### Input Parameters:
Historical daily sales figures, price discount percentages, advertising spend, seasonal index, lead time variability

### Output Parameters:
30-day demand predictions, forecast variance, recommended order quantities, bullwhip effect ratio

---

## 📊 Empirical Findings & Benchmark Results
XGBoost achieved superior predictive performance with RMSE of 28.4 and R2 = 0.912 (vs SVR at 0.841 and MLR at 0.765); mitigated bullwhip order amplification by 27.4%

---

## 🏗️ Implementation & Architectural Architecture
Implemented in Python using xgboost and scikit-learn; feature importance analysis highlighted promotional discount depth and trailing 7-day sales as primary drivers.

---

## ⚠️ Research Gaps & Identified Limitations
Small regional sample size; lacks neural sequence modeling or attention mechanisms; does not incorporate multi-echelon network rebalancing.

---

## 🔗 Network Graph Connections
### Connected Autonomous Agents
- [[Demand Forecasting Agent]]
- [[Pricing & Revenue Management Agent]]

### Connected Methods & Algorithms
- [[Classical & Hybrid Machine Learning Forecasting (XGBoost, LSTM, RF)]]

### Connected Benchmark Datasets
- [[UCI Online Retail Dataset]]

### Evaluated Performance Metrics
- [[Forecasting Accuracy Metrics (MAPE, RMSE, sMAPE, CRPS)]]

### Critical Research Gaps
- [[Causal Inference vs Correlation in Supply Chains Gap]]
