---
title: Hierarchical Proximal Policy Optimization (PPO)
tags: [method, ppo, hierarchical-rl, policy-gradient]
type: method
---

# Hierarchical Proximal Policy Optimization (PPO)

Hierarchical PPO stabilizes policy gradients across deep supply chain organizational hierarchies (Corporate Strategic $\rightarrow$ Regional DC $\rightarrow$ Local Store).

## Clipped Surrogate Objective
For agent $i$ at hierarchy level $l$:
$$L^{\text{CLIP}}(\theta) = \hat{\mathbb{E}}_t \left[ \min\left(r_t(\theta) \hat{A}_t, \, \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon) \hat{A}_t\right) \right]$$
Where probability ratio $r_t(\theta) = \frac{\pi_\theta(a_t | s_t)}{\pi_{\theta_{\text{old}}}(a_t | s_t)}$.

## Bounded Advantage Variance Across Echelons
A core theorem proven in the MARIOD framework ensures advantage variance remains strictly bounded across hierarchy height $h$:
$$\text{Var}[A_i^l] \le \frac{2 \gamma^2 R_{\max}^2}{(1-\gamma)^4} (1 + \alpha_l \cdot h)$$

---
## Connected Nodes
- **Agents**: [[Inventory Optimization Agent]], [[Manufacturing & Scheduling Agent]]
- **Related Methods**: [[Multi-Agent Deep Reinforcement Learning (MARL)]]
- **Key Papers**:
  - [[Paper - MARIOD Multi-Agent Reinforcement Learning (Yang et al. 2025)]]
  - [[Paper - Deep Learning Order Classification (Garine & Chakrabortty 2025)]]
