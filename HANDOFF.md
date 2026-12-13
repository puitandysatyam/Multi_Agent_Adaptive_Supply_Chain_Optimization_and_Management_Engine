# Project Handoff Context: Multi-Agent Adaptive Supply Chain Engine

## Goal & Collaboration
- Project: Multi_Agent_Adaptive_Supply_Chain_Optimization_and_Management_Engine (4th-year engineering).
- Authors: Satyam Puitandy (Demand Agent Lead), Reetam Shyamal, Ishan Sawarn
- Mentor: Prof. Shreosee Bhattacharya
- Working style: pair-programmer/mentor; no vibe-coding; verify understanding at key steps.
- Docs: architectural/modeling decisions logged in Obsidian `knowledge_base/00_MOC_and_Architecture/Architecture_Decision_Log.md` (ADRs 001-009), referencing papers in `knowledge_base/05_Research_Papers/`.

## Architecture Decisions (ADRs 001-009)
1. Probabilistic forecasting (P10/P50/P90) over point averages — asymmetric cost, bullwhip. Downstream contract: Supplier A baseline P10/P50 (cheap/slow), Supplier B flexible upside P90-P50 (fast).
2. Hybrid multi-agent: Layer 1 numerical ML/OR, Layer 2 LLM/ADK orchestration. Build ML first, then ADK.
3. Real data first (UCI Online Retail) + adapter pattern. Canonical raw input: [date, sku_id, store_or_region, quantity_sold, unit_price] + optional [is_promo, discount_pct, external_signal]. Features engineered internally.
4. LightGBM-quantile selected for Brain 2 via rolling-origin backtest (WAPE 0.84, pinball 13.49/63.24, coverage 0.804) vs XGBoost-quantile, seasonal naive, 7-day MA.
5. Perishable decay dynamics (Vázquez-Serrano et al. 2025) — ODE dI/dt+θI=-D(p), optimal cycle T*, MILP hooks.
6. Auto-retrain on Hoeffding-bound concept drift — cooldown, min-samples, multiplier guards.
7. Adapter pattern for canonical data contracts (adapters/{demand,inventory,procurement}.py).
8. End-to-end multi-agent simulation loop (simulation_loop.py) — 300-day run, 3 SKUs × 3 warehouses.
9. Dynamic regime_z computation from demand history (was hardcoded to 0.0, now dynamic).

## Implementation Status (as of 2026-12-13)
- ✅ Core agent framework (BaseAgent, MessageBus)
- ✅ Demand Agent (LightGBM quantile + regime classifier)
- ✅ Inventory Agent wrapper (upstream 3-engine + MILP, auto-retrain)
- ✅ Procurement Agent wrapper (upstream 3-engine + MILP)
- ✅ Coordinator (deterministic arbiter, regime-adaptive weights, conflict resolution)
- ✅ Synthetic dataset (9 tables, 730 days, 3 SKUs, 3 warehouses, 4 suppliers)
- ✅ Perishable decay module (ODE simulation, MILP hooks, wired into simulation loop)
- ✅ Auto-retrain on concept drift (maybe_auto_retrain, record_sample_for_retrain)
- ✅ Adapters for canonical data contracts
- ✅ End-to-end simulation loop (300-day run, 100% service level)
- ⚠️ Auto-retrain needs 60+ samples (currently accumulating, triggers at day ~60+)
- ⚠️ Perishable decay: spoilage cost wired, target-stock adjustment pending
- ❌ SimPy discrete-event simulation (using pandas loop)
- ❌ MARL extension (future work)
- ❌ Evaluation metrics persistence (no CSV/DB logging)

## Key Notes
- Top-5 SKU scope is a debugging choice, not permanent.
- LSTM temporal extractor deferred (see knowledge_base future-upgrade note).
- Auto-retraining on drift logged as proposed innovation, not yet quantitatively validated.
- Google ADK wrapping deferred (optional).
- Drift detection is engineering heuristic, not literature-backed.

## How to Run
```bash
.venv\Scripts\python simulation_loop.py
```

## Knowledge Base (Obsidian Vault)
Location: `knowledge_base/`
- ADRs: `00_MOC_and_Architecture/Architecture_Decision_Log.md`
- Implementation status: `06_Gaps_and_Future_Roadmap/Implementation_Status.md`
- Next steps: `06_Gaps_and_Future_Roadmap/Next_Steps_Plan.md`
- Research papers: `05_Research_Papers/` (25 papers)
- Gap analysis: `06_Gaps_and_Future_Roadmap/` (12 gap nodes)

## Rules for All Agents/Team Members
1. **Always ground decisions in knowledge base** — read relevant ADRs and paper nodes before implementing.
2. **Update knowledge base** after any significant change — implementation status, ADRs, gap nodes.
3. **Log assumptions** in Architecture_Decision_Log.md with literature citations.
4. **Check present gaps** in `06_Gaps_and_Future_Roadmap/` before starting new work.
5. **Reference papers** by author and year (e.g., Yang et al. 2025, Vázquez-Serrano et al. 2025).
6. **No IoT/sensor data** — explicitly excluded from scope.
7. **Verify understanding** at key steps — no vibe-coding.