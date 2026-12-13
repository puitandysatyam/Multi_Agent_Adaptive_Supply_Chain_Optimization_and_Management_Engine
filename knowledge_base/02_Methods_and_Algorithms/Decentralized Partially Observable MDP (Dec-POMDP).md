---
title: Decentralized Partially Observable MDP (Dec-POMDP)
tags: [method, dec-pomdp, game-theory, reinforcement-learning]
type: method
---

# Decentralized Partially Observable MDP (Dec-POMDP)

A Dec-POMDP models collaborative multi-agent systems where each agent makes individual decisions based on incomplete, localized observations.

## Formal Definition
Defined as an 8-tuple:
$$\langle \mathcal{N}, \mathcal{S}, \{\mathcal{A}_i\}, \mathcal{T}, \{\mathcal{R}_i\}, \{\mathcal{O}_i\}, \mathcal{Z}, \gamma \rangle$$
- $\mathcal{N}$: Set of agents (Store managers, DC dispatchers, corporate planners).
- $\mathcal{S}$: Global state space (total network pipeline inventory, external shocks).
- $\mathcal{A}_i$: Action space for agent $i$ (order quantities $q_i^t$, lateral transshipments $r_i^t$).
- $\mathcal{Z}(o_i | s, \mathbf{a})$: Observation probability function capturing sensor noise and missing inventory telemetry.

---
## Connected Nodes
- **Architecture**: [[Multi-Agent Adaptive Supply Chain Architecture]], [[Agent Communication & Coordination Protocol]]
- **Agents**: [[Inventory Optimization Agent]], [[Demand Forecasting Agent]]
- **Key Papers**:
  - [[Paper - MARIOD Multi-Agent Reinforcement Learning (Yang et al. 2025)]]
