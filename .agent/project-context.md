# Project Context for Agents & Team Members

## What This Project Is
A multi-agent adaptive supply chain optimization engine built as a 4th-year BTech capstone project. Three specialized agents (Demand, Inventory, Procurement) coordinate via an observe→analyze→propose contract, with a deterministic Coordinator as arbiter.

## Tech Stack
- Python 3.11+ (tested on 3.14)
- LightGBM, XGBoost, PyTorch, scikit-learn
- PuLP/OR-Tools for MILP optimization
- pandas, numpy, scipy
- Obsidian knowledge base (Markdown)

## Directory Structure
```
Multi_Agent_Adaptive_Supply_Chain_Optimization_and_Management_Engine/
├── .agent/                    # Agent instructions (in parent dir)
├── src/inventory/             # Upstream inventory agent code
├── src/procurement/           # Upstream procurement agent code
├── agents/                    # Wrapper agents (demand, inventory, procurement, coordinator, base, perishable_decay)
├── adapters/                  # Canonical data contract adapters
├── models/                    # Trained models (demand lgbm, inventory bundle, procurement bundle)
├── data/                      # Synthetic supply chain datasets
├── knowledge_base/            # Obsidian vault (ADRs, papers, gaps, metrics)
├── simulation_loop.py         # Main entry point
├── requirements.txt           # Python dependencies
├── HANDOFF.md                 # Project handoff context
└── .gitignore                 # Git ignore rules
```

## Knowledge Base Navigation
- **ADRs:** `knowledge_base/00_MOC_and_Architecture/Architecture_Decision_Log.md`
- **Implementation status:** `knowledge_base/06_Gaps_and_Future_Roadmap/Implementation_Status.md`
- **Next steps:** `knowledge_base/06_Gaps_and_Future_Roadmap/Next_Steps_Plan.md`
- **Research papers:** `knowledge_base/05_Research_Papers/` (25 papers)
- **Gap analysis:** `knowledge_base/06_Gaps_and_Future_Roadmap/` (12 gap nodes)
- **Metrics:** `knowledge_base/04_Metrics_and_Evaluation/`

## When Making Changes
1. Read relevant ADRs first
2. Implement the change
3. Update Implementation_Status.md
4. Update Next_Steps_Plan.md if priorities shift
5. Add new ADR if architectural decision made
6. Update HANDOFF.md if major milestone reached