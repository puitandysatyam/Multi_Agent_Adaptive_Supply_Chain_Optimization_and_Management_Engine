---
title: "Paper - Inflation Effects on SC Strategies (Chayjan et al. 2025)"
authors: "Kosar Akhavan Chayjan, Jafar Razmi, Saman Hassanzadeh Amin"
year: 2025
journal: "Supply Chain Analytics (Vol 9, Article 100100)"
publication: "Elsevier (ScienceDirect)"
doi: "https://doi.org/10.1016/j.sca.2025.100100"
tags: [paper, research, supply-chain, review]
type: paper
---

# Paper - Inflation Effects on SC Strategies (Chayjan et al. 2025)

## 📌 Bibliographic Metadata
- **Authors:** Kosar Akhavan Chayjan, Jafar Razmi, Saman Hassanzadeh Amin
- **Publication Year:** 2025
- **Journal / Venue:** Supply Chain Analytics (Vol 9, Article 100100)
- **Publisher / Model:** Elsevier (ScienceDirect)
- **Institutional Location:** University of Tehran (Iran) & Toronto Metropolitan University (Canada)
- **Article DOI / Link:** [https://doi.org/10.1016/j.sca.2025.100100](https://doi.org/10.1016/j.sca.2025.100100)
- **Code & Repository:** Mathematica symbolic derivation code included in supplementary files
- **Dataset Source:** Macroeconomic inflation time series from Central Bank statistics applied to benchmark supply chain parameters

---

## 🔬 Dataset & Data Points
500 numerical scenario simulations across varying inflation rates (5% to 45%) and price elasticity coefficients

---

## 🛠️ Methodological Approach
Game Theory, Non-cooperative Stackelberg Game, Centralized vs. Decentralized Contract Modeling, Sensitivity Optimization

---

## 📥 Input & Output Parameter Schema
### Input Parameters:
Inflation rates (iota), raw material cost escalation rates, price sensitivity of consumer demand (epsilon), inventory holding interest rate, wholesale prices, retail markups

### Output Parameters:
Equilibrium wholesale price (w*), retail price (p*), order quantities (Q*), channel profits, advance purchasing contract threshold

---

## 📊 Empirical Findings & Benchmark Results
Demonstrates that under high inflation (>20%), advance purchasing contracts with price hedging increase total supply chain profitability by 18.4% compared to standard spot replenishment; decentralized pricing causes severe double marginalization

---

## 🏗️ Implementation & Architectural Architecture
Analytical closed-form derivations solved and validated in Wolfram Mathematica and MATLAB; concave profit functions proved via Hessian matrix negative definiteness.

---

## ⚠️ Research Gaps & Identified Limitations
Assumes price-dependent linear demand; neglects stochastic inflation spikes or exchange rate shocks; does not account for supplier capacity constraints.

---

## 🔗 Network Graph Connections
### Connected Autonomous Agents
- [[Pricing & Revenue Management Agent]]
- [[Procurement & Sourcing Agent]]

### Connected Methods & Algorithms
- [[Game-Theoretic Equilibrium & Stackelberg Models]]

### Connected Benchmark Datasets
- [[Corporación Favorita Grocery Dataset]]

### Evaluated Performance Metrics
- [[Inventory Control Metrics (Service Level, Stockout Rate, Turnover)]]

### Critical Research Gaps
- [[Multi-Echelon Stochastic Lead Time & Reverse Logistics Gap]]
