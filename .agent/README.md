# Agent Instructions & Project Context

## Project
Multi-Agent Adaptive Supply Chain Optimization and Management Engine
Location: `e:/Projects/Multi_Agent_Adaptive_Supply_Chain_Optimization_and_Management_Engine/`

## Working Rules
1. **Ground every decision in the knowledge base** — read `knowledge_base/00_MOC_and_Architecture/Architecture_Decision_Log.md` (ADRs 001-009) and relevant paper nodes in `knowledge_base/05_Research_Papers/` before implementing.
2. **Update the knowledge base** after any significant change — `Implementation_Status.md`, `Next_Steps_Plan.md`, ADRs, gap nodes.
3. **Log assumptions** in Architecture_Decision_Log.md with literature citations (author + year).
4. **Check present gaps** in `knowledge_base/06_Gaps_and_Future_Roadmap/` before starting new work.
5. **No IoT/sensor data** — explicitly excluded from scope.
6. **Verify understanding** at key steps — no vibe-coding.
7. **Cite papers** by author and year (e.g., Yang et al. 2025, Vázquez-Serrano et al. 2025).

## Key Literature
- Yang et al. 2025 (MARIOD): Multi-agent RL for inventory optimization, probabilistic forecasting
- Rahman et al. 2025: Systematic review of e-commerce demand forecasting
- Sheikh et al. 2025: Hybrid ML demand forecasting
- Vázquez-Serrano et al. 2025: Perishable inventory pricing dynamics (ODE decay model)

## Architecture (3 Agents)
- **Demand Agent:** LightGBM quantile (P10/P50/P90) + regime classifier (Normal/Surge/Slump)
- **Inventory Agent:** Regime classifier + MILP optimizer (reorder qty, warehouse transfers)
- **Procurement Agent:** Supplier allocation MILP (cheap/slow vs fast/expensive)
- **Coordinator:** Deterministic arbiter, regime-adaptive weights, conflict resolution

## Key Files
- `simulation_loop.py` — main entry point
- `agents/` — wrapper agents
- `src/inventory/` — upstream inventory code
- `src/procurement/` — upstream procurement code
- `adapters/` — canonical data contracts
- `models/` — trained models
- `data/` — synthetic supply chain datasets
- `knowledge_base/` — Obsidian vault (ADRs, papers, gaps, metrics)

## How to Run
```bash
.venv\Scripts\python simulation_loop.py
```

## Current Status
- End-to-end simulation running (300 days, 3 SKUs × 3 warehouses)
- 100% service level, ~$4,069/day avg cost, ~105 units/day spoilage
- 224 drift alerts, 0 retrain events (accumulating samples)
- Auto-retrain needs 60+ samples to trigger
- Perishable decay: spoilage cost wired, target-stock adjustment pending