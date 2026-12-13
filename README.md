# Multi-Agent Adaptive Supply Chain Optimization Engine

A multi-agent supply chain optimization system with **Demand**, **Inventory**, and **Procurement** agents that coordinate through an observe→analyze→propose contract. Features perishable decay modeling (Vázquez-Serrano et al. 2025), concept-drift detection with auto-retraining, and end-to-end simulation.

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    Coordinator (Arbiter)                     │
│   Regime-adaptive weights · Conflict resolution · Output     │
└──────────┬──────────────┬──────────────┬────────────────────┘
           │              │              │
    ┌──────▼──────┐ ┌─────▼─────┐ ┌────▼──────────┐
    │ Demand Agent│ │Inventory  │ │ Procurement   │
    │ LightGBM    │ │ Agent     │ │ Agent         │
    │ Quantile    │ │ 3-Engine  │ │ 3-Engine      │
    │ P10/P50/P90 │ │ + MILP    │ │ + MILP        │
    │ + Regime    │ │           │ │               │
    └─────────────┘ └───────────┘ └───────────────┘
           │              │              │
    ┌──────▼──────────────▼──────────────▼──────────────┐
    │  Shared Data: data/supply_chain/*.csv (single     │
    │  source of truth)                                 │
    └──────────────────────────────────────────────────┘
```

### Key Components

| Component | Location | Description |
|---|---|---|
| Demand Agent | `agents/demand_agent.py` | LightGBM quantile forecasting + regime classifier (Surge/Normal/Slump) |
| Inventory Agent | `agents/inventory_agent.py` | 3-engine (regime classifier + MILP optimizer) + auto-retrain on drift |
| Procurement Agent | `agents/procurement_agent.py` | Supplier MILP allocation with risk-adjusted costs |
| Coordinator | `agents/coordinator.py` | Deterministic arbiter with regime-adaptive weights |
| Perishable Decay | `agents/perishable_decay.py` | ODE decay model dI/dt+θI=-D(p) + MILP hooks |
| Base Framework | `agents/base_agent.py` | BaseAgent, MessageBus, validate_proposal |
| Adapters | `adapters/` | Canonical data contract adapters |

### Data Flow

```
data/supply_chain/*.csv  (single source of truth)
    ├── inventory.csv, demand.csv, procurement_orders.csv
    ├── products.csv, warehouses.csv, suppliers.csv
    ├── shipments.csv, disruptions.csv, retailers.csv
    ↓
simulation_loop.py  (builds inv_rich, proc_rich in-memory)
    ↓
Demand Agent → Inventory Agent → Procurement Agent → Coordinator
    ↓
Perishable Decay → Spoilage Cost
    ↓
Drift Detection (Hoeffding-bound) → Auto-Retrain
```

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run simulation (300 days, 3 SKUs, 3 warehouses)
python simulation_loop.py

# Explainability trace
python explainability_report.py

# Evaluate demand model on synthetic data
python temp_eval_demand.py  # (if available)
```

## Project Structure

```
├── agents/          # Agent wrappers + base framework
├── adapters/        # Canonical data contract adapters
├── src/             # Upstream source code (demand, inventory, procurement)
├── data/            # Supply chain dataset (single source of truth)
├── models/          # Trained LightGBM quantile models
├── knowledge_base/  # Obsidian vault (ADRs, research, roadmap)
├── simulation_loop.py  # Main entry point
├── explainability_report.py  # Input→Output trace
├── HANDOFF.md       # Project handoff context
└── requirements.txt
```

## Key Decisions (ADRs)

- **ADR-001**: Dual-engine (regime classifier + quantile regressor) over point forecasts
- **ADR-002**: Hybrid multi-agent (Layer 1 ML/OR, Layer 2 LLM/ADK)
- **ADR-003**: Real data first + adapter pattern
- **ADR-004**: LightGBM-quantile for demand (WAPE 0.84 on UCI, 0.056 on synthetic)
- **ADR-005**: Perishable decay dynamics (Vázquez-Serrano et al. 2025)
- **ADR-006**: Auto-retrain on Hoeffding-bound concept drift
- **ADR-007**: Adapter pattern for canonical data contracts
- **ADR-008**: End-to-end multi-agent simulation loop (300-day run)
- **ADR-009**: Dynamic regime_z computation from demand history

## Simulation Results

| Metric | Value |
|---|---|
| Days | 300 |
| SKUs | 3 |
| Warehouses | 3 |
| Service Level | 100% |
| Avg Daily Cost | $162,722 |
| Avg Daily Spoilage | 15,347 units |
| Drift Alerts | 0 |
| Retrain Events | 0 |

## Dependencies

- Python 3.10+
- LightGBM, scikit-learn, pandas, numpy, scipy
- joblib for model persistence

See `requirements.txt` for full list.

## References

- Yang et al. (2025) — Multi-agent supply chain optimization
- Rahman et al. (2025) — Adaptive demand forecasting
- Sheikh et al. (2025) — Inventory optimization under uncertainty
- Vázquez-Serrano et al. (2025) — Perishable decay dynamics (ODE dI/dt+θI=-D(p))