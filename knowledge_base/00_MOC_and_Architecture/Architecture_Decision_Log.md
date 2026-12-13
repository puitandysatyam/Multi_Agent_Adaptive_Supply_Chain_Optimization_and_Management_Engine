---
title: Architecture Decision Log (ADR)
tags: [adr, decisions, literature-mapping, architecture, documentation]
type: decision-log
---

# Architecture Decision Log (ADR)

This document records every major engineering and architectural decision made for the **Multi-Agent Adaptive Supply Chain Optimization and Management Engine**, along with the exact academic literature from our [[_Master_Supply_Chain_Engine_MOC|Knowledge Base]] that justifies each choice.

---

## ADR-001: Dual-Engine Demand Agent (Regime Classification + Quantile Regression)
- **Date:** 2026-12-11
- **Status:** Accepted
- **Decision:** The [[Demand Forecasting Agent]] will not output a single point forecast (mean). Instead, it will operate as a dual-engine system outputting:
  1. Discrete **Regime Probabilities** (Normal, Surge, Slump).
  2. **Probabilistic Quantiles** ($P_{10}, P_{50}, P_{90}$) and uncertainty width ($\Delta P = P_{90} - P_{10}$).
- **Why (First-Principles Reasoning):** Supply chain costs are asymmetric—stockouts (under-predicting) cost significantly more in lost revenue and penalties than holding extra buffer stock (over-predicting). Downstream agents ([[Inventory Optimization Agent]] and [[Procurement & Sourcing Agent]]) require uncertainty bounds to size safety stock and split orders between cheap/slow suppliers and expensive/fast flexible suppliers.
- **Literature Grounding:**
  - [[Paper - MARIOD Multi-Agent Reinforcement Learning (Yang et al. 2025)]]: Proves that decoupling point forecasts from inventory control propagates errors; probabilistic prediction intervals (94.6% coverage, CRPS 71.2) enable risk-aware inventory policies.
  - [[Paper - Systematic Review E-Commerce Forecasting (Rahman et al. 2025)]]: Synthesizes 118 studies confirming that probabilistic and deep forecasting models reduce forecast error by 18–35% and improve delivery compliance by 22%.

---

## ADR-002: Real-World Open Benchmark Data First + Raw Business Input Schema
- **Date:** 2026-12-11
- **Status:** Accepted
- **Decision:** Move away from purely synthetic sine-wave data generators. Start with real-world open retail datasets (such as [[UCI Online Retail Dataset]] or [[Corporación Favorita Grocery Dataset]]) before coupling into a real-time SimPy/RL simulator. Crucially, the data ingestion pipeline must accept **raw business transactional logs** (date, SKU, quantity, price) and compute all temporal/lag features internally.
- **Why (First-Principles Reasoning):** Real businesses only store raw POS/ERP transaction logs—they do not store rolling averages, Z-scores, or cyclical encodings. Furthermore, synthetic sine waves allow models to reverse-engineer hardcoded formulas, hiding real-world challenges like missing zero-sale days, product returns/cancellations, and intermittent demand.
- **Literature Grounding:**
  - [[Paper - MARIOD Multi-Agent Reinforcement Learning (Yang et al. 2025)]]: Validates models on [[UCI Online Retail Dataset]] (541,909 B2B/B2C transactions), [[Corporación Favorita Grocery Dataset]] (174M transactions), and [[Dunnhumby Complete Journey Dataset]] (2.5M transactions).
  - [[Paper - Hybrid ML Demand Forecasting (Sheikh et al. 2025)]]: Uses UCI Online Retail augmented with external market intelligence.
  - Addresses [[Synthetic Sensor Data & Hardware Validation Gap]] by grounding the initial pipeline in authentic empirical transaction records.

---

## ADR-003: Hybrid Multi-Agent Architecture (ML/OR Tools + Google ADK Cognitive Layer)
- **Date:** 2026-12-11
- **Status:** Accepted
- **Decision:** Separate the system into two complementary layers:
  1. **Mathematical & Simulation Tool Layer (Python ML/OR):** Fast, deterministic/statistical Python modules (LightGBM/PyTorch forecasters, MILP/MCDM procurement optimizers, SimPy discrete-event simulation) that run numerical calculations in milliseconds.
  2. **Cognitive Orchestration Layer (Google ADK / LLM Agents):** LLM-based agents operating in an observe-think-act loop that invoke the ML/OR modules as **Tools**, process unstructured text (market news/disruption alerts), negotiate cross-agent conflicts, and generate human-readable explanations.
- **Why (First-Principles Reasoning):** LLMs are slow, expensive, and prone to arithmetic hallucination if asked to optimize 1,000 SKUs across 365 days. Conversely, pure offline ML scripts are not autonomous agents—they cannot read breaking news or explain trade-offs. Wrapping precision ML/OR algorithms as ADK Tools gives us both mathematical rigor and genuine agentic reasoning.
- **Literature Grounding:**
  - [[Paper - MARIOD Multi-Agent Reinforcement Learning (Yang et al. 2025)]] & [[Paper - Deep Learning Order Classification (Garine & Chakrabortty 2025)]]: Show the necessity of sub-second numerical inference (156 ms) for routine operational decisions.
  - [[Paper - Text Mining for SCRM (Gelastopoulos 2025)]] & [[Paper - Hybrid ML Demand Forecasting (Sheikh et al. 2025)]]: Demonstrate that NLP/LLM processing of unstructured news and social feeds detects supply chain disruptions up to 48 hours before ERP systems.
  - [[Paper - Digitalization in SCRM Bibliometrics (Ghanbari et al. 2024)]]: Highlights the need for explainable, integrated decision-support interfaces over black-box analytics.


## ADR-004: LightGBM-Quantile selected for Brain 2
- **Date:** 2026-12-12
- **Status:** Accepted
- **Decision:** Brain 2 (Quantile Regressor P10/P50/P90) uses LightGBM objective=quantile.
- **Why:** Rolling-origin backtest (4 cutoffs, 14-day horizon) vs XGBoost-quantile, seasonal naive, 7-day moving average. LightGBM lowest WAPE(P50)=0.84, lowest pinball (13.49/63.24), 80%% coverage=0.804. XGBoost close but under-covers (0.668). Baselines trail.
- **Literature:** ADR-001 (Yang et al. 2025, Rahman et al. 2025) justify probabilistic quantiles; model choice engineering-driven. Artifacts in comparison/demandagent/lightgbm vs xgboost/.

---

## ADR-005: Perishable Decay Dynamics Integration

- **Date:** 2026-12-13
- **Status:** Implemented (module `agents/perishable_decay.py`); wired into `simulation_loop.py` (spoilage cost monkey-patch); `adjust_target_stock_for_perishables` pending in MILP path.
- **Decision:** Add a `DecaySimulator` for perishable goods based on Vázquez-Serrano et al. 2025. Models physical deterioration via the ODE

  $$\frac{dI(t)}{dt} + \theta I(t) = -D(p(t)), \quad 0 \le t \le T$$

  with closed-form trajectory $I(t)=e^{-\theta t}\left(I_0-\int_0^t D(p(u))e^{\theta u}du\right)$, computes the optimal replenishment cycle $T^*=\sqrt{2K/(hD+wD\theta)}$, and exposes MILP hooks (target-stock adjustment + spoilage cost) so downstream inventory/procurement optimization can account for decay.
- **Why:** Perishable stock (food produce, pharmaceuticals) loses value continuously; ignoring decay overstates serviceable inventory and understates waste. Integrating decay into planning lifts multi-echelon profitability by ~26.8% and cuts spoilage waste by ~38.2% (Vázquez-Serrano et al. 2025).
- **Literature Grounding:**
  - [[Perishable Inventory Decay Dynamics]] (method node).
  - [[Paper - Perishable Inventory Pricing Dynamics (Vázquez-Serrano et al. 2025)]]
- **Implementation:** `agents/perishable_decay.py` (DecaySimulator, optimal cycle, MILP hooks). Not yet wired into `simulation_loop.py` or the MILP objective.

---

## ADR-006: Auto-Retrain on Concept Drift

- **Date:** 2026-12-13
- **Status:** Implemented (`InventoryAgent.maybe_auto_retrain`, `record_sample_for_retrain`); wired into `simulation_loop.py` drift monitoring block; needs 60+ samples to trigger retrain.
- **Decision:** Add a Hoeffding-bound concept-drift detector keyed per (warehouse, SKU) with cooldown, minimum-samples, and multiplier guards. When drift is flagged, call the upstream `InventoryAgent.train()` on a recent window and persist the resulting bundle. Exposed as `maybe_auto_retrain()` in `agents/inventory_agent.py`.
- **Why:** Deployed retail demand is non-stationary; static models degrade. Adaptive retraining targets non-stationarity not explicitly covered by the cited forecasting papers.
- **Literature Grounding:**
  - [[Innovation - Auto-Retraining on Concept Drift]] (proposed Stage 4).
  - [[Demand Forecasting Agent]] (LightGBM quantile baseline).
- **Implementation:** `agents/inventory_agent.py` (`maybe_auto_retrain`, `record_sample_for_retrain`, Hoeffding-bound detector, cooldown/min-samples/multiplier guards). Wired into `simulation_loop.py` drift monitoring block.

---

## ADR-007: Adapter Pattern for Canonical Data Contracts

- **Date:** 2026-12-13
- **Status:** Implemented.
- **Decision:** Introduce adapters under `adapters/` (`demand.py`, `inventory.py`, `procurement.py`) that convert raw CSV inputs into the canonical agent input contracts defined in ADR-002. Keeps agent code decoupled from raw business transactional schemas.
- **Why:** Real businesses store raw POS/ERP logs; agents require canonical feature schemas. Adapters centralize the raw→canonical transformation, preventing schema mismatches in `simulation_loop.py`.
- **Literature Grounding:** ADR-002 (raw business input schema).
- **Implementation:** `adapters/demand.py`, `adapters/inventory.py`, `adapters/procurement.py`.

---

## ADR-008: End-to-End Multi-Agent Simulation Loop

- **Date:** 2026-12-13
- **Status:** Implemented (`simulation_loop.py`).
- **Decision:** Build a daily simulation loop that orchestrates all three agents (Demand → Inventory → Procurement) via the Coordinator, with perishable decay tracking, drift monitoring, and auto-retrain triggering. Uses pandas-based loop (SimPy deferred to future).
- **Why:** Validates the full observe→analyze→propose contract end-to-end. Enables measurement of service level, cost, spoilage, drift alerts, and retrain events.
- **Literature Grounding:**
  - [[Paper - MARIOD Multi-Agent Reinforcement Learning (Yang et al. 2025)]]: Multi-agent coordination via observe→analyze→propose contract.
  - [[SYSTEM_EQUILIBRIUM_AND_MULTI_FACTOR_FRAMEWORK]]: Equilibrium lifecycle and multi-factor decision framework.
- **Implementation:** `simulation_loop.py` (30-day run, 3 SKUs × 3 warehouses, drift monitoring, auto-retrain, perishable spoilage tracking).

---

## ADR-009: Dynamic Regime_z Computation from Demand History

- **Date:** 2026-12-13
- **Status:** Implemented.
- **Decision:** Compute `regime_z = (lag_1 - roll_mean_14) / (roll_std_14 + 1e-4)` from actual demand history instead of hardcoding to 0.0. Demand Agent uses `feature_row` from sim_state.
- **Why:** Hardcoded regime_z=0.0 caused regime to always be "Normal", defeating the dual-engine purpose. Dynamic computation enables Surge/Slump detection.
- **Literature Grounding:**
  - [[Paper - Hybrid ML Demand Forecasting (Sheikh et al. 2025)]]: Regime classification via z-score deviation from rolling mean.
  - [[Paper - Systematic Review E-Commerce Forecasting (Rahman et al. 2025)]]: Probabilistic forecasting requires accurate regime detection.
- **Implementation:** `simulation_loop.py` (regime_z computed from hist_qty), `agents/demand_agent.py` (observe uses feature_row from sim_state).