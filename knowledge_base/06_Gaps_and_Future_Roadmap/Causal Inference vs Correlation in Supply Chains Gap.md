---
title: Causal Inference vs Correlation in Supply Chains Gap
tags: [gap, causal-inference, correlation, endogeneity, machine-learning]
type: gap
---

# Causal Inference vs Correlation in Supply Chains Gap

Current state-of-the-art transformer and attention architectures discover statistical correlations between marketing promotions, external economic factors, and customer demand, but fail to establish true causal relationships.

## Key Research Vulnerabilities
- Confounding endogeneity: Did a promotional discount truly cause a sales surge, or was it timed during an organic holiday demand spike?
- Inability to evaluate counterfactual policies (e.g., "What would have occurred had we not matched competitor pricing?").
- Risk of promotional cannibalization across adjacent product families being misattributed as organic category growth.

---
## Connected Agents & Papers
- **Agents**: [[Demand Forecasting Agent]], [[Pricing & Revenue Management Agent]], [[Quality Management Agent]]
- **Key Papers**: [[Paper - MARIOD Multi-Agent Reinforcement Learning (Yang et al. 2025)]], [[Paper - Text Mining for SCRM (Gelastopoulos 2025)]], [[Paper - Hybrid ML Demand Forecasting (Sheikh et al. 2025)]]

---

## Implementation Status (2026-12-13)

- **Status:** Pure ML (LightGBM quantile) with no causal structure. Confounding/endogeneity not addressed. Gap remains.
'''