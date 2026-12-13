---
title: "Paper - Perishable Inventory Pricing Dynamics (Vázquez-Serrano et al. 2025)"
authors: "Jesus Isaac Vazquez-Serrano, Leopoldo Eduardo Cardenas-Barron, Julio C. Vicencio-Ortiz, Neale R. Smith, Rafael Ernesto Bourguet-Diaz"
year: 2025
journal: "Supply Chain Analytics (Vol 9, Article 100082)"
publication: "Elsevier (ScienceDirect)"
doi: "https://doi.org/10.1016/j.sca.2025.100082"
tags: [paper, research, supply-chain, review]
type: paper
---

# Paper - Perishable Inventory Pricing Dynamics (Vázquez-Serrano et al. 2025)

## 📌 Bibliographic Metadata
- **Authors:** Jesus Isaac Vazquez-Serrano, Leopoldo Eduardo Cardenas-Barron, Julio C. Vicencio-Ortiz, Neale R. Smith, Rafael Ernesto Bourguet-Diaz
- **Publication Year:** 2025
- **Journal / Venue:** Supply Chain Analytics (Vol 9, Article 100082)
- **Publisher / Model:** Elsevier (ScienceDirect)
- **Institutional Location:** Tecnologico de Monterrey, School of Engineering and Sciences, Monterrey, Mexico
- **Article DOI / Link:** [https://doi.org/10.1016/j.sca.2025.100082](https://doi.org/10.1016/j.sca.2025.100082)
- **Code & Repository:** Optimization scripts provided in supplementary repository
- **Dataset Source:** Empirical grocery retail data for fresh produce and dairy products in Mexico

---

## 🔬 Dataset & Data Points
2,500 simulation instances across varying product shelf lives (5 days to 60 days) and decay rate functions

---

## 🛠️ Methodological Approach
Non-linear Mathematical Programming, Differential Equations for Exponential Product Deterioration, Global Optimization Algorithms

---

## 📥 Input & Output Parameter Schema
### Input Parameters:
Product perishability decay rate (theta), shelf-life horizon, price-dependent demand function, ordering costs, holding costs for perishable goods, disposal costs of spoiled inventory

### Output Parameters:
Optimal replenishment cycle length (T*), dynamic retail pricing strategy (p*(t)), order batch size (Q*), total supply chain joint profit

---

## 📊 Empirical Findings & Benchmark Results
Joint optimization of dynamic pricing and replenishment cycles boosts multi-echelon profitability by 26.8% and reduces spoiled inventory waste by 38.2% compared to fixed-pricing policies

---

## 🏗️ Implementation & Architectural Architecture
Solved in Maple and Python with SciPy optimization modules; proved objective function concavity with respect to cycle time and price.

---

## ⚠️ Research Gaps & Identified Limitations
Assumes zero replenishment lead time; perishability rate is modeled as deterministic without considering temperature fluctuations during transit.

---

## 🔗 Network Graph Connections
### Connected Autonomous Agents
- [[Pricing & Revenue Management Agent]]
- [[Inventory Optimization Agent]]

### Connected Methods & Algorithms
- [[Perishable Inventory Decay Dynamics]]
- [[Game-Theoretic Equilibrium & Stackelberg Models]]

### Connected Benchmark Datasets
- [[Corporación Favorita Grocery Dataset]]

### Evaluated Performance Metrics
- [[Inventory Control Metrics (Service Level, Stockout Rate, Turnover)]]
- [[Sustainability & ESG Metrics (Emissions, Circularity Index)]]

### Critical Research Gaps
- [[Multi-Echelon Stochastic Lead Time & Reverse Logistics Gap]]
