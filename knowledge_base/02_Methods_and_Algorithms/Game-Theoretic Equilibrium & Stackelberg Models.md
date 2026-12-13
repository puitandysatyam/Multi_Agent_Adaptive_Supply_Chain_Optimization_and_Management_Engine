---
title: Game-Theoretic Equilibrium & Stackelberg Models
tags: [method, game-theory, stackelberg, nash-equilibrium, pricing]
type: method
---

# Game-Theoretic Equilibrium & Stackelberg Models

Game theory models strategic interactions between independent commercial supply chain entities with competing profit objectives.

## Stackelberg Leader-Follower Dynamics
In a multi-channel supply chain, the manufacturer acts as the Stackelberg leader setting wholesale price $w$, while retailers act as followers determining retail prices $p_i$:
$$\max_w \Pi_M(w, \mathbf{p}^*(w)) \quad \text{s.t.} \quad \mathbf{p}^*(w) = \arg\max_{\mathbf{p}} \sum_{i} \Pi_{R_i}(p_i, \mathbf{p}_{-i}, w)$$

## Collusion Deterrence Mechanism
Penalty trigger strategies enforce compliance by monitoring price deviations across online and offline retail channels, restoring manufacturer profits by **21.5%**.

---
## Connected Nodes
- **Agents**: [[Pricing & Revenue Management Agent]], [[Procurement & Sourcing Agent]]
- **Key Papers**:
  - [[Paper - Collusion Management in Multi-Channel SC (Sarabi et al. 2025)]]
  - [[Paper - Inflation Effects on SC Strategies (Chayjan et al. 2025)]]
