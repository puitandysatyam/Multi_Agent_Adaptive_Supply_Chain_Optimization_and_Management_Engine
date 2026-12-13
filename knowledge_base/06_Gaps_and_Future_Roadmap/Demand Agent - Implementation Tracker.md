---
title: Demand Agent - Implementation Tracker
tags: [tracker, demand-agent, implementation]
type: tracker
---
# Demand Agent - Implementation Tracker

## Linked Nodes
- [[Demand Forecasting Agent]]
- [[Architecture_Decision_Log]]
- [[Classical & Hybrid Machine Learning Forecasting (XGBoost, LSTM, RF)]]
- [[Multi-Modal Transformers & Cross-Modal Attention]]
- [[Paper - MARIOD Multi-Agent Reinforcement Learning (Yang et al. 2025)]]
- [[Paper - Systematic Review E-Commerce Forecasting (Rahman et al. 2025)]]
- [[Paper - Hybrid ML Demand Forecasting (Sheikh et al. 2025)]]

## Stage 1 - Data Reality & Ingestion (DONE)
- Notebook: step1_data_prep.ipynb
- Output: data/processed/daily_sku.csv (5 SKUs, 1870 rows)
- Steps: drop Quantity<=0, UnitPrice<=0, missing StockCode; drop InvoiceNo starting C; daily aggregation sum Qty/mean price; top-5 by total volume; reindex complete daily range; Qty=0, price=ffill.

## Stage 2 - Feature Engineering (DONE)
- Script: step2_feature.py
- Output: data/processed/features.csv (1800 rows, 14 cols)
- Features: dow_sin/cos, lag_1/7/14, roll_mean/std_7/14 (shift(1) before rolling), regime_z.

## Stage 3 - Two-Brain Modeling (DONE)
- Comparison: step3_model_comparison.py -> comparison/demandagent/lightgbm vs xgboost/ (CSVs + PNGs)
- Winner: LightGBM-quantile (WAPE 0.84, pinball 13.49/63.24, coverage 0.804)
- Main: step3_modeling.py -> models/lgbm_q{10,50,90}.joblib (holdout MAE 1266.80, coverage 0.814)
- Brain 1: regime classifier (Normal/Surge/Slump) via regime_z thresholds.
- Brain 2: LightGBM quantile P10/P50/P90.

## Stage 4 - Agent Loop & Interface (DONE)
- Script: step4_agent_loop.py
- Functions: run_day, detect_drift, retrain, handoff_payload
- Output: handoff/*.json (Supplier A baseline P10/P50 + Supplier B upside P90-P50)
- Innovation: auto-retraining on drift (see Innovation - Auto-Retraining on Concept Drift)

## Deferred / Future
- Google ADK tool wrapping (ADR-003)
- LSTM temporal extractor (Future Upgrade - LSTM Temporal Extractor)
- Expand beyond top-5 SKUs
- Quantitative validation of drift innovation
