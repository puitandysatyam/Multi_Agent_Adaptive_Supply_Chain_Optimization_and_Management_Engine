# Project Handoff Context: Multi-Agent Adaptive Supply Chain Engine

## Goal & Collaboration
- Project: Multi_Agent_Adaptive_Supply_Chain_Optimization_and_Management_Engine (4th-year engineering).
- My scope: Demand Agent (teammate Reetam: Procurement Agent).
- Working style: pair-programmer/mentor; no vibe-coding; verify understanding at key steps.
- Docs: architectural/modeling decisions logged in Obsidian `Architecture_Decision_Log.md` (ADRs 001-004), referencing papers in `papers/`.

## Architecture Decisions (ADRs 001-004)
1. Probabilistic forecasting (P10/P50/P90) over point averages — asymmetric cost, bullwhip. Downstream contract: Supplier A baseline P10/P50 (cheap/slow), Supplier B flexible upside P90-P50 (fast).
2. Hybrid multi-agent: Layer 1 numerical ML/OR, Layer 2 LLM/ADK orchestration. Build ML first, then ADK.
3. Real data first (UCI Online Retail) + adapter pattern. Canonical raw input: [date, sku_id, store_or_region, quantity_sold, unit_price] + optional [is_promo, discount_pct, external_signal]. Features engineered internally.
4. LightGBM-quantile selected for Brain 2 via rolling-origin backtest (WAPE 0.84, pinball 13.49/63.24, coverage 0.804) vs XGBoost-quantile, seasonal naive, 7-day MA.

## Demand Agent 4-Stage Roadmap — STATUS: COMPLETE
- Stage 1 (Data): `step1_data_prep.ipynb` → `data/processed/daily_sku.csv` (top-5 SKUs, 1,870 rows, zero missing).
- Stage 2 (Features): `step2_feature.py` → `data/processed/features.csv` (1,800 rows, 14 cols: lags 1/7/14, rolling mean/std 7/14 with .shift(1), dow_sin/cos, regime_z).
- Stage 3 (Modeling): `step3_model_comparison.py` (metrics + plots in `comparison/demandagent/lightgbm vs xgboost/`); `step3_modeling.py` (Brain 1 regime classifier + Brain 2 LightGBM quantile; models in `models/`; holdout MAE 1266.80, coverage 0.814).
- Stage 4 (Agent loop): `step4_agent_loop.py` (run_day, detect_drift, retrain, handoff_payload; handoff JSONs in `handoff/`).

## Key Notes
- Top-5 SKU scope is a debugging choice, not permanent.
- LSTM temporal extractor deferred (see Obsidian future-upgrade note); trigger on residual autocorrelation/plateau.
- Auto-retraining on drift logged as proposed innovation (MAE>1.5x baseline OR coverage<0.65 over 14d), not yet quantitatively validated.
- Google ADK wrapping deferred (optional).
- Drift detection not literature-backed; engineering heuristic.

## Immediate Next Step
Optional: Stage 4 ADK tool wrapping, expand beyond top-5 SKUs, validate drift innovation quantitatively, or move to Procurement Agent integration with Reetam.