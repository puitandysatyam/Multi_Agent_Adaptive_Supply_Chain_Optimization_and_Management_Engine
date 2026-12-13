---
title: Manufacturing & Scheduling Agent
tags: [agent, manufacturing, scheduling, fms, ppo]
type: agent
---

# Manufacturing & Scheduling Agent

The **Manufacturing & Scheduling Agent** synchronizes shop-floor production lines, automated machine tool allocation, and Automated Guided Vehicle (AGV) transport in Flexible Manufacturing Systems (FMS).

## Core Responsibilities
- Multi-class industrial order priority classification using Deep Neural Networks.
- Dynamic machine tool dispatch and makespan ($C_{\max}$) minimization via MOEA/D and NSGA-III.
- Dispatch Automated Guided Vehicles (AGVs) while monitoring battery depletion states.
- Re-schedule production queues dynamically upon unexpected CNC machine breakdowns.

## Inter-Agent Connections
- Ingests incoming batch production orders from [[Demand Forecasting Agent]].
- Triggers raw material replenishment requests to [[Inventory Optimization Agent]] and [[Procurement & Sourcing Agent]].
- Coordinates finished goods transfer with [[Logistics & Vehicle Routing Agent]].

---
## Connected Nodes
- **Methods**: [[Hierarchical Proximal Policy Optimization (PPO)]], [[Drone Routing Metaheuristics (NSGA-II, PSO, GA)]]
- **Datasets**: [[Manufacturing Tile LCA Energy Dataset]], [[UCI Online Retail Dataset]]
- **Metrics**: [[Logistics & Transportation Metrics (Latency, Utilization, Cost)]]
- **Key Papers**:
  - [[Paper - Deep Learning Order Classification (Garine & Chakrabortty 2025)]]
  - [[Paper - Multi-Objective FMS Optimization (Mahmud & Chakrabortty 2025)]]
- **Research Gaps**: [[Computational Scalability & Edge Deployment Gap]]
