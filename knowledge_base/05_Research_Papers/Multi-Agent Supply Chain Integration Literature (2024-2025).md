---
title: Multi-Agent Supply Chain Integration Literature (2024-2025)
tags: [literature, multi-agent, integration, predict-then-optimize, review]
type: note
---
# Multi-Agent Supply Chain Integration Literature (2024-2025)

## Key Findings

1. Scenario Predict-then-Optimize (ScPO) outperforms classic PtO for inventory routing. Transportation Science (2025), DOI 10.1287/trsc.2024.0613.
2. MARIOD multi-agent deep RL: 18.2% lower forecast error, 23.5% fewer stockouts, 96.5% service level. Sensors 25(8):2428 (2025).
3. CTDE-based MARL synchronizes demand prediction + replenishment, suppresses bullwhip. ACM (2025), DOI 10.1145/3783779.3783842.
4. HAPPO multi-agent RL: hybrid selfish+system objective works best; upfront info sharing critical. PMC (2024).
5. Agentic LLM systems (InvAgent, AAIPS): zero-shot adaptive inventory/procurement, ~30% stockout reduction, ~15% holding cost reduction. arXiv 2407.11384, 2511.23366.
6. LLM consensus-seeking frameworks reduce bullwhip up to 92.8% cost and 66.2% bullwhip. IJPR (2025), DOI 10.1080/00207543.2025.2604311.
7. Georgia Tech multi-agent prediction/decision architecture: node-level agents + network-wide optimization + readiness framework.
8. Joint vehicle scheduling + inventory via graph attention + MARL: 8.1% stockout under high disturbance. Neural Computing (2025), DOI 10.1007/s00521-025-11661-0.

## Cross-Cutting Themes
- Prediction-decision integration: joint/end-to-end over stepwise predict-then-optimize.
- Coordination: CTDE (RL), neighbor negotiation (LLM), info sharing + tools, hierarchical.
- Bullwhip mitigation: upfront info sharing, LLM negotiation, joint optimization.
- Architecture: node-level autonomy + network-level coherence.
- Data fusion: IoT + historical sales + external signals.

## Connected Nodes
- [[Demand Forecasting Agent]]
- [[Architecture_Decision_Log]]
- [[Multi-Agent Adaptive Supply Chain Architecture]]
- [[Autonomous Decision-Making Pipeline]]
