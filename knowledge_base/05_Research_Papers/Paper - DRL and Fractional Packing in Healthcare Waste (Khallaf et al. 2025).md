---
title: "Paper - DRL and Fractional Packing in Healthcare Waste (Khallaf et al. 2025)"
authors: "Norhan Khallaf, Osama Abdel-Raouf, Mohiy Hadhoud, Mohamed Dawam, Ahmed Kafafy"
year: 2025
journal: "Supply Chain Analytics (Vol 9, Article 100095)"
publication: "Elsevier (ScienceDirect)"
doi: "https://doi.org/10.1016/j.sca.2025.100095"
tags: [paper, research, supply-chain, review]
type: paper
---

# Paper - DRL and Fractional Packing in Healthcare Waste (Khallaf et al. 2025)

## 📌 Bibliographic Metadata
- **Authors:** Norhan Khallaf, Osama Abdel-Raouf, Mohiy Hadhoud, Mohamed Dawam, Ahmed Kafafy
- **Publication Year:** 2025
- **Journal / Venue:** Supply Chain Analytics (Vol 9, Article 100095)
- **Publisher / Model:** Elsevier (ScienceDirect)
- **Institutional Location:** Faculty of Artificial Intelligence, Menoufia University, Shibin El-Kom, Egypt
- **Article DOI / Link:** [https://doi.org/10.1016/j.sca.2025.100095](https://doi.org/10.1016/j.sca.2025.100095)
- **Code & Repository:** Benchmark problem instances and code available on GitHub upon request
- **Dataset Source:** Menoufia Governorate healthcare waste collection tracking records

---

## 🔬 Dataset & Data Points
42 hospital waste collection nodes, 1 central treatment facility, 1,850 historical waste collection routes across 12 months

---

## 🛠️ Methodological Approach
Deep Q-Network (DQN) / Policy Gradient Reinforcement Learning coupled with Fractional 2D/3D Knapsack Packing and GRASP metaheuristic

---

## 📥 Input & Output Parameter Schema
### Input Parameters:
Biohazard waste volume/weight per medical center, hazardous decay rate, truck volumetric capacity, vehicle payload, transit time, infection risk index

### Output Parameters:
Vehicle routing sequence, waste bin fractional packing configuration, fleet departure schedule, cumulative travel distance, exposure hazard score

---

## 📊 Empirical Findings & Benchmark Results
Reduced total logistics costs by 23.8%, shortened travel distance by 19.4%, and raised truck payload utilization from 74% to 93% with zero medical waste over-accumulation

---

## 🏗️ Implementation & Architectural Architecture
PyTorch simulation; state vector represents hospital backlog and truck coordinates; action space selects next pickup node and fractional bin allocation; reward penalizes travel distance and waste expiration.

---

## ⚠️ Research Gaps & Identified Limitations
Single-depot assumption; does not model unexpected biohazard outbreaks or dynamic urban traffic congestion.

---

## 🔗 Network Graph Connections
### Connected Autonomous Agents
- [[Logistics & Vehicle Routing Agent]]
- [[Sustainability & Circular Economy Agent]]

### Connected Methods & Algorithms
- [[Fractional Packing & 3D Bin Packing Algorithms]]
- [[Multi-Agent Deep Reinforcement Learning (MARL)]]

### Connected Benchmark Datasets
- [[Healthcare Waste Logistics Dataset]]

### Evaluated Performance Metrics
- [[Logistics & Transportation Metrics (Latency, Utilization, Cost)]]
- [[Sustainability & ESG Metrics (Emissions, Circularity Index)]]

### Critical Research Gaps
- [[Multi-Echelon Stochastic Lead Time & Reverse Logistics Gap]]
