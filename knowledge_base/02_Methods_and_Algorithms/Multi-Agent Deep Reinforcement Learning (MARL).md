---
title: Multi-Agent Deep Reinforcement Learning (MARL)
tags: [method, marl, reinforcement-learning, actor-critic, ppo]
type: method
---

# Multi-Agent Deep Reinforcement Learning (MARL)

Multi-Agent Deep Reinforcement Learning (MARL) extends classical single-agent RL to multi-entity environments where agents learn decentralized policies while interacting in shared or competitive dynamics.

## Mathematical Formulation
In a multi-agent Markov game or [[Decentralized Partially Observable MDP (Dec-POMDP)]] defined by $\langle \mathcal{N}, \mathcal{S}, \{\mathcal{A}_i\}, \mathcal{T}, \{\mathcal{R}_i\}, \{\mathcal{O}_i\}, \gamma \rangle$:
- Agent $i$ receives local observation $o_i \in \mathcal{O}_i$ and executes action $a_i \sim \pi_{\theta_i}(a_i | o_i)$.
- Joint action $\mathbf{a} = (a_1, \dots, a_N)$ transitions environment state according to $\mathcal{T}(s' | s, \mathbf{a})$.
- The expected discounted return for agent $i$ is:
$$J(\theta_i) = \mathbb{E}_{\mathbf{a} \sim \boldsymbol{\pi}} \left[ \sum_{t=0}^\infty \gamma^t R_i(s_t, \mathbf{a}_t) \right]$$

## Hierarchical Centralized Training with Decentralized Execution (CTDE)
During training, a centralized critic $V_{\theta_c}(s)$ ingests full global supply chain state information to compute generalized advantage estimates (GAE). At runtime, decentralized actors $\pi_{\theta_i}(o_i, h_i)$ make split-second local decisions conditioned on inter-agent messages $h_i$.

---
## Connected Nodes
- **Agents**: [[Inventory Optimization Agent]], [[Logistics & Vehicle Routing Agent]], [[Manufacturing & Scheduling Agent]]
- **Related Methods**: [[Hierarchical Proximal Policy Optimization (PPO)]], [[Decentralized Partially Observable MDP (Dec-POMDP)]]
- **Key Papers**:
  - [[Paper - MARIOD Multi-Agent Reinforcement Learning (Yang et al. 2025)]]
  - [[Paper - DRL and Fractional Packing in Healthcare Waste (Khallaf et al. 2025)]]
