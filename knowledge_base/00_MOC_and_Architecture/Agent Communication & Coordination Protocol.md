---
title: Agent Communication & Coordination Protocol
tags: [communication, graph-attention, coordination, dec-pomdp]
type: protocol
---

# Agent Communication & Coordination Protocol

In a distributed multi-agent supply chain, agents cannot broadcast entire state vectors to all peers without saturating network bandwidth and introducing combinatorial latency. The engine uses a **Graph Attention Network (GAT)** communication protocol.

## Mathematical Formulation
Let $\mathcal{G} = (\mathcal{V}, \mathcal{E})$ represent the supply chain network graph, where each agent $i \in \mathcal{V}$ possesses a local latent observation vector $o_i^t$. The inter-agent message $h_i^t$ is computed via attention-weighted aggregation over neighbors $\mathcal{N}_i$:

$$lpha_{ij} = rac{\exp\left(	ext{LeakyReLU}\left(a^T [W o_i^t \,\|\, W o_j^t]ight)ight)}{\sum_{k \in \mathcal{N}_i} \exp\left(	ext{LeakyReLU}\left(a^T [W o_i^t \,\|\, W o_k^t]ight)ight)}$$

$$h_i^t = \sigma\left(\sum_{j \in \mathcal{N}_i} lpha_{ij} W o_j^tight)$$

Where:
- $W$ is a learnable linear transformation matrix.
- $a$ is the attention weight vector.
- $lpha_{ij}$ denotes the communication importance agent $i$ assigns to agent $j$.

## Communication Efficiency
In empirical validation by [[Paper - MARIOD Multi-Agent Reinforcement Learning (Yang et al. 2025)]], this protocol achieved an ultra-low communication overhead factor of **0.35**, allowing sub-second inference (**156 ms**) across 92 store nodes and distribution centers.

---
## Connected Nodes
- **Framework**: [[Multi-Agent Adaptive Supply Chain Architecture]], [[Decentralized Partially Observable MDP (Dec-POMDP)]]
- **Agents**: [[Demand Forecasting Agent]], [[Inventory Optimization Agent]], [[Procurement & Sourcing Agent]]
- **Algorithms**: [[Multi-Agent Deep Reinforcement Learning (MARL)]], [[Hierarchical Proximal Policy Optimization (PPO)]]
