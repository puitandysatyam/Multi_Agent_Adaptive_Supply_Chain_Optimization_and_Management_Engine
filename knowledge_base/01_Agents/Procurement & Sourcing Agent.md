---
title: Procurement & Sourcing Agent
tags: [agent, procurement, supplier-selection, mcdm, industry4-0]
type: agent
---

# Procurement & Sourcing Agent

The **Procurement & Sourcing Agent** automates supplier qualification, performance evaluation, dynamic order allocation, and contract delay hedging under supply chain uncertainties.

## Core Responsibilities
- Multi-criteria supplier performance scoring across price, lead time reliability, quality defect rates, carbon footprints, and Industry 4.0 digital readiness.
- Solve bi-objective order allocation problems under supplier capacity limits and delivery delay risks.
- Mitigate price inflation shocks via advance purchase contract hedging.
- Audit supplier compliance in tandem with the [[Quality Management Agent]] and [[Identity & Provenance Agent]].

## Mathematical Formulation
Implements a multi-phase analytics framework:
1. **Fuzzy Best-Worst Method (F-BWM)**: Computes optimal criteria weights $w_j^*$.
2. **Fuzzy TOPSIS**: Calculates closeness coefficients $CC_i$ to rank candidate suppliers.
3. **Bi-Objective MINLP Order Allocation**:
   $$\min Z_1 = \sum_{i=1}^M \sum_{j=1}^N P_{ij} Q_{ij} + \sum_{i=1}^M \text{DelayCost}(Q_{ij})$$
   $$\max Z_2 = \sum_{i=1}^M \text{I4.0\_Readiness}_i \cdot Q_{ij}$$
   Subject to: $\sum_j Q_{ij} \le \text{Capacity}_i$, $\sum_i Q_{ij} = \text{Demand}_j$.

## Inter-Agent Connections
```mermaid
graph LR
    ProcureAgent["Procurement & Sourcing Agent"]
    InvAgent["Inventory Optimization Agent"] -->|Order Requirements| ProcureAgent
    ProcureAgent -->|Defect Audit Requests| QualityAgent["Quality Management Agent"]
    RiskAgent["Supply Chain Risk Agent"] -->|Supplier Disruption Alerts| ProcureAgent
    ProcureAgent -->|Identity Verification| IdentityAgent["Identity & Provenance Agent"]
    ProcureAgent -->|Hedging Contracts| PriceAgent["Pricing & Revenue Management Agent"]
```

---
## Connected Nodes
- **Methods**: [[Multi-Criteria Decision Making (Fuzzy BWM & TOPSIS)]], [[Game-Theoretic Equilibrium & Stackelberg Models]]
- **Datasets**: [[Dunnhumby Complete Journey Dataset]], [[Manufacturing Tile LCA Energy Dataset]]
- **Metrics**: [[Logistics & Transportation Metrics (Latency, Utilization, Cost)]], [[Risk & Resilience Metrics (TTR, Vulnerability Index, Disruption Absorption)]]
- **Key Papers**:
  - [[Paper - Multi-Phase Analytics Supplier Selection (Shidpour et al. 2025)]]
  - [[Paper - Decision Criteria Validation TDA (Theunissen et al. 2025)]]
  - [[Paper - Quality Management Energy Supply Chains (Abudu & Agbeko 2025)]]
  - [[Paper - Inflation Effects on SC Strategies (Chayjan et al. 2025)]]
  - [[Paper - Sustainable Luxury Decision Making (Mancusi et al. 2025)]]
- **Research Gaps**: [[Autonomous Multi-Agent Conflict Resolution Gap]]
