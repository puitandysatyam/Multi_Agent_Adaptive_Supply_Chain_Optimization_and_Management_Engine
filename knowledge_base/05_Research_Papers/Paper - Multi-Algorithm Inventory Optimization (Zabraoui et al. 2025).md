---
title: "Paper - Multi-Algorithm Inventory Optimization (Zabraoui et al. 2025)"
authors: "Oussama Zabraoui, Yahya Hmamou, Anas Chafi, Salaheddine Kammouri Alami"
year: 2025
journal: "Supply Chain Analytics (Vol 9, Article 100098)"
publication: "Elsevier (ScienceDirect)"
doi: "https://doi.org/10.1016/j.sca.2025.100098"
tags: [paper, research, supply-chain, review]
type: paper
---

# Paper - Multi-Algorithm Inventory Optimization (Zabraoui et al. 2025)

## 📌 Bibliographic Metadata
- **Authors:** Oussama Zabraoui, Yahya Hmamou, Anas Chafi, Salaheddine Kammouri Alami
- **Publication Year:** 2025
- **Journal / Venue:** Supply Chain Analytics (Vol 9, Article 100098)
- **Publisher / Model:** Elsevier (ScienceDirect)
- **Institutional Location:** Higher School of Technology, Sidi Mohamed Ben Abdellah University, Fez, Morocco
- **Article DOI / Link:** [https://doi.org/10.1016/j.sca.2025.100098](https://doi.org/10.1016/j.sca.2025.100098)
- **Code & Repository:** Available upon reasonable request to authors
- **Dataset Source:** Simulated multi-echelon benchmark instances (Silver-Meal & Wagner-Whitin extensions)

---

## 🔬 Dataset & Data Points
1,200 simulated supply chain instances across varying demand variance, network echelons, and catalog sizes (50 to 500 SKUs)

---

## 🛠️ Methodological Approach
Comparative Metaheuristic Optimization: Genetic Algorithm (GA), Simulated Annealing (SA), Particle Swarm Optimization (PSO), and Hybrid GA-PSO

---

## 📥 Input & Output Parameter Schema
### Input Parameters:
Holding cost (h), fixed ordering cost (K), stockout penalty (p), lead time (L), demand mean (mu) and variance (sigma2), storage limits

### Output Parameters:
Optimal reorder point (s*), order-up-to level (S*), total annual inventory costs, algorithm convergence iterations, stockout probability

---

## 📊 Empirical Findings & Benchmark Results
Hybrid GA-PSO achieved lowest average total cost (14.6% lower than SA, 8.2% lower than standalone GA); 31% faster convergence than PSO; 98.4% service level maintained

---

## 🏗️ Implementation & Architectural Architecture
MATLAB and Python implementation; penalty barrier objective function for capacity constraints; population size 50-200 with adaptive mutation rate decay.

---

## ⚠️ Research Gaps & Identified Limitations
Assumes stationary normal demand distributions and constant lead times; lacks support for lateral transshipments and perishable product expiration.

---

## 🔗 Network Graph Connections
### Connected Autonomous Agents
- [[Inventory Optimization Agent]]
- [[Manufacturing & Scheduling Agent]]

### Connected Methods & Algorithms
- [[Drone Routing Metaheuristics (NSGA-II, PSO, GA)]]
- [[Decentralized Partially Observable MDP (Dec-POMDP)]]

### Connected Benchmark Datasets
- [[Corporación Favorita Grocery Dataset]]

### Evaluated Performance Metrics
- [[Inventory Control Metrics (Service Level, Stockout Rate, Turnover)]]

### Critical Research Gaps
- [[Multi-Echelon Stochastic Lead Time & Reverse Logistics Gap]]
