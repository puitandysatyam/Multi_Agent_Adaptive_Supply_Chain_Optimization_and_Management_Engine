---
title: "Paper - Deep Learning Order Classification (Garine & Chakrabortty 2025)"
authors: "Ramakrishna Garine, Ripon K. Chakrabortty"
year: 2025
journal: "Supply Chain Analytics (Vol 9, Article 100088)"
publication: "Elsevier (ScienceDirect)"
doi: "https://doi.org/10.1016/j.sca.2025.100088"
tags: [paper, research, supply-chain, review]
type: paper
---

# Paper - Deep Learning Order Classification (Garine & Chakrabortty 2025)

## 📌 Bibliographic Metadata
- **Authors:** Ramakrishna Garine, Ripon K. Chakrabortty
- **Publication Year:** 2025
- **Journal / Venue:** Supply Chain Analytics (Vol 9, Article 100088)
- **Publisher / Model:** Elsevier (ScienceDirect)
- **Institutional Location:** Capability Systems Centre, University of New South Wales (UNSW) Canberra, Australia
- **Article DOI / Link:** [https://doi.org/10.1016/j.sca.2025.100088](https://doi.org/10.1016/j.sca.2025.100088)
- **Code & Repository:** GitHub repository hosted by UNSW Capability Systems Centre
- **Dataset Source:** Industrial manufacturing order repository augmented with discrete-event simulation

---

## 🔬 Dataset & Data Points
65,000 industrial order transactions from multi-echelon manufacturing networks

---

## 🛠️ Methodological Approach
Deep Neural Networks (DNN) for multi-class order classification integrated with Proximal Policy Optimization (PPO) reinforcement learning for dynamic dispatch

---

## 📥 Input & Output Parameter Schema
### Input Parameters:
Customer tier, order volume, due date tightness, fulfillment lead times, machine capacity availability, raw material inventory buffers

### Output Parameters:
Order priority classes (Urgent, High, Normal, Deferrable), dynamic batch allocation schedule, expected completion time, order lateness penalty cost

---

## 📊 Empirical Findings & Benchmark Results
Classification accuracy of 94.8% (vs 86.2% for Random Forest); RL policy optimization reduced delayed order penalties by 32.4% and improved machine utilization by 19.1%

---

## 🏗️ Implementation & Architectural Architecture
Python implementation using PyTorch and Stable-Baselines3; Deep Actor-Critic with Generalized Advantage Estimation (GAE); state includes order queue vectors, action sets dispatch order.

---

## ⚠️ Research Gaps & Identified Limitations
High computational retraining time under non-stationary order distribution shifts; lacks integration with upstream supplier raw material disruptions.

---

## 🔗 Network Graph Connections
### Connected Autonomous Agents
- [[Manufacturing & Scheduling Agent]]
- [[Demand Forecasting Agent]]

### Connected Methods & Algorithms
- [[Hierarchical Proximal Policy Optimization (PPO)]]
- [[Multi-Agent Deep Reinforcement Learning (MARL)]]

### Connected Benchmark Datasets
- [[UCI Online Retail Dataset]]

### Evaluated Performance Metrics
- [[Logistics & Transportation Metrics (Latency, Utilization, Cost)]]

### Critical Research Gaps
- [[Computational Scalability & Edge Deployment Gap]]
