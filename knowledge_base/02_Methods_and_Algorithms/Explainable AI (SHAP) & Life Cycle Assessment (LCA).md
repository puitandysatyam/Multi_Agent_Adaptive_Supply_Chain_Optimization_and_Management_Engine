---
title: Explainable AI (SHAP) & Life Cycle Assessment (LCA)
tags: [method, xai, shap, lca, sustainability, carbon]
type: method
---

# Explainable AI (SHAP) & Life Cycle Assessment (LCA)

Combines ISO 14040 Life Cycle Assessment with explainable machine learning to unpack black-box industrial emissions predictions into exact physical engineering drivers.

## SHapley Additive exPlanations (SHAP)
Computes Shapley values from cooperative game theory:
$$\phi_i(x) = \sum_{S \subseteq F \setminus \{i\}} \frac{|S|! (|F| - |S| - 1)!}{|F|!} \left[ f_x(S \cup \{i\}) - f_x(S) \right]$$
Identified kiln thermal recovery efficiency as contributing **44%** of emissions variance in ceramic tile production, guiding targeted adjustments that reduced carbon emissions by **14.7%**.

---
## Connected Nodes
- **Agents**: [[Sustainability & Circular Economy Agent]], [[Quality Management Agent]]
- **Datasets**: [[Manufacturing Tile LCA Energy Dataset]]
- **Key Papers**:
  - [[Paper - Technological Sustainability Black-Box to Insight (Vacchi et al. 2025)]]
