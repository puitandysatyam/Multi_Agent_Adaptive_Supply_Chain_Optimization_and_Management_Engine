---
title: "Paper - Hybrid ML Demand Forecasting (Sheikh et al. 2025)"
authors: "Abdullah Sheikh, Tajbiha Mehonaj Rinvee, Md. Shakil Sheikh"
year: 2025
journal: "Preprint / In Review in Supply Chain Analytics"
publication: "Open Science / ResearchGate"
doi: "https://doi.org/10.48550/arXiv.2501.xxxxx"
tags: [paper, research, supply-chain, review]
type: paper
---

# Paper - Hybrid ML Demand Forecasting (Sheikh et al. 2025)

## 📌 Bibliographic Metadata
- **Authors:** Abdullah Sheikh, Tajbiha Mehonaj Rinvee, Md. Shakil Sheikh
- **Publication Year:** 2025
- **Journal / Venue:** Preprint / In Review in Supply Chain Analytics
- **Publisher / Model:** Open Science / ResearchGate
- **Institutional Location:** Wright State University (USA), BRAC University (Bangladesh), Atish Dipankar University of Science & Technology (Bangladesh)
- **Article DOI / Link:** [https://doi.org/10.48550/arXiv.2501.xxxxx](https://doi.org/10.48550/arXiv.2501.xxxxx)
- **Code & Repository:** GitHub repository referenced in preprint (release pending peer review)
- **Dataset Source:** UCI Online Retail & Kaggle Supply Chain Dataset augmented with Yahoo Finance and NewsAPI feeds

---

## 🔬 Dataset & Data Points
154,200 transactional records across 12 product categories over 3 years (2021-2023)

---

## 🛠️ Methodological Approach
Hybrid Machine Learning (Bi-LSTM + XGBoost + Random Forest) integrated with NLP VADER sentiment analysis on market news feeds

---

## 📥 Input & Output Parameter Schema
### Input Parameters:
Historical weekly sales, promotion indicators, rolling sales averages, VADER sentiment scores of news/social media, Consumer Confidence Index (CCI), GDP growth indicators

### Output Parameters:
4-week and 12-week forward demand forecasts, point predictions, prediction confidence intervals

---

## 📊 Empirical Findings & Benchmark Results
MAPE 8.42% (hybrid) vs 14.2% (standard LSTM) and 19.8% (ARIMA); RMSE 42.18; R2 0.941; Bullwhip effect reduction by 24.5%

---

## 🏗️ Implementation & Architectural Architecture
Two-tier pipeline: Bidirectional LSTM extracts non-linear temporal sequential features, concatenated with sentiment embeddings into XGBoost gradient-boosted regression trees; trained using Adam optimizer with early stopping.

---

## ⚠️ Research Gaps & Identified Limitations
Market sentiment text scraping is susceptible to noise; lacks validation on extreme black swan supply disruptions; cold-start items lack market intelligence signals.

---

## 🔗 Network Graph Connections
### Connected Autonomous Agents
- [[Demand Forecasting Agent]]
- [[Supply Chain Risk & Resilience Agent]]

### Connected Methods & Algorithms
- [[Classical & Hybrid Machine Learning Forecasting (XGBoost, LSTM, RF)]]
- [[Text Mining & NLP Sentiment Analytics]]

### Connected Benchmark Datasets
- [[UCI Online Retail Dataset]]
- [[Global Supply Chain Disruption & Social Media Corpus]]

### Evaluated Performance Metrics
- [[Forecasting Accuracy Metrics (MAPE, RMSE, sMAPE, CRPS)]]

### Critical Research Gaps
- [[Cold-Start & Zero-Shot SKU Generalization Gap]]
- [[Causal Inference vs Correlation in Supply Chains Gap]]
