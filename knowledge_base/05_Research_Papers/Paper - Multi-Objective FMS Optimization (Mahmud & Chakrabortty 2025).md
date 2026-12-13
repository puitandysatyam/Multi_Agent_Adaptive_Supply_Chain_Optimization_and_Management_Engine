---
title: "Paper - Multi-Objective FMS Optimization (Mahmud & Chakrabortty 2025)"
authors: "Shahed Mahmud, Ripon K. Chakrabortty"
year: 2025
journal: "Supply Chain Analytics (Vol 9, Article 100091)"
publication: "Elsevier (ScienceDirect)"
doi: "https://doi.org/10.1016/j.sca.2025.100091"
tags: [paper, research, supply-chain, review]
type: paper
---

# Paper - Multi-Objective FMS Optimization (Mahmud & Chakrabortty 2025)

## 📌 Bibliographic Metadata
- **Authors:** Shahed Mahmud, Ripon K. Chakrabortty
- **Publication Year:** 2025
- **Journal / Venue:** Supply Chain Analytics (Vol 9, Article 100091)
- **Publisher / Model:** Elsevier (ScienceDirect)
- **Institutional Location:** Capability Systems Centre, University of New South Wales (UNSW) Canberra, Australia
- **Article DOI / Link:** [https://doi.org/10.1016/j.sca.2025.100091](https://doi.org/10.1016/j.sca.2025.100091)
- **Code & Repository:** Source code hosted at UNSW Capability Systems Centre repository
- **Dataset Source:** Flexible Manufacturing System benchmark instances adapted from OR-Library

---

## 🔬 Dataset & Data Points
40 job batches, 12 CNC workstations, 6 Automated Guided Vehicles (AGVs), 2,400 scheduling run iterations

---

## 🛠️ Methodological Approach
Multi-Objective Evolutionary Algorithm based on Decomposition (MOEA/D) and NSGA-III combined with Mixed-Integer Linear Programming (MILP)

---

## 📥 Input & Output Parameter Schema
### Input Parameters:
Job processing times, machine setup times, machine tool compatibility, AGV transport velocities, procurement lead times, customer due dates

### Output Parameters:
Makespan (Cmax), total manufacturing and transport cost, machine idle time, total order tardiness, AGV battery dispatch schedule

---

## 📊 Empirical Findings & Benchmark Results
MOEA/D achieved highest hypervolume indicator (0.884 vs 0.821 for NSGA-II); reduced makespan by 16.5% and energy consumption by 12.3% with zero tardiness across 95% of orders

---

## 🏗️ Implementation & Architectural Architecture
Implemented in Python with DEAP framework and Gurobi solver for bounding; discrete-event simulation validates robustness against unexpected machine breakdowns.

---

## ⚠️ Research Gaps & Identified Limitations
Deterministic machine processing and setup times assumed; does not model raw material supply chain disruptions or dynamic worker shifts.

---

## 🔗 Network Graph Connections
### Connected Autonomous Agents
- [[Manufacturing & Scheduling Agent]]
- [[Procurement & Sourcing Agent]]

### Connected Methods & Algorithms
- [[Drone Routing Metaheuristics (NSGA-II, PSO, GA)]]

### Connected Benchmark Datasets
- [[Manufacturing Tile LCA Energy Dataset]]

### Evaluated Performance Metrics
- [[Logistics & Transportation Metrics (Latency, Utilization, Cost)]]

### Critical Research Gaps
- [[Computational Scalability & Edge Deployment Gap]]
