---
title: "Paper - Multi-Phase Analytics Supplier Selection (Shidpour et al. 2025)"
authors: "Hesam Shidpour, Nima Karimi, George Baryannis, Mohsen Shidpour"
year: 2025
journal: "Supply Chain Analytics (Vol 9, Article 100094)"
publication: "Elsevier (ScienceDirect)"
doi: "https://doi.org/10.1016/j.sca.2025.100094"
tags: [paper, research, supply-chain, review]
type: paper
---

# Paper - Multi-Phase Analytics Supplier Selection (Shidpour et al. 2025)

## 📌 Bibliographic Metadata
- **Authors:** Hesam Shidpour, Nima Karimi, George Baryannis, Mohsen Shidpour
- **Publication Year:** 2025
- **Journal / Venue:** Supply Chain Analytics (Vol 9, Article 100094)
- **Publisher / Model:** Elsevier (ScienceDirect)
- **Institutional Location:** University of Hormozgan (Iran), University of Huddersfield (UK), Payame Noor University (Iran)
- **Article DOI / Link:** [https://doi.org/10.1016/j.sca.2025.100094](https://doi.org/10.1016/j.sca.2025.100094)
- **Code & Repository:** GAMS mathematical models provided in online supplementary material
- **Dataset Source:** Automotive parts manufacturing supply chain case study (Middle East)

---

## 🔬 Dataset & Data Points
28 industrial supplier candidates evaluated across 14 multi-criteria metrics over 4 fiscal quarters

---

## 🛠️ Methodological Approach
Hybrid Multi-Phase Analytics: Fuzzy Best-Worst Method (F-BWM) for weighting + Fuzzy TOPSIS for ranking + Bi-objective Mixed-Integer Non-Linear Programming (MINLP) with epsilon-constraint

---

## 📥 Input & Output Parameter Schema
### Input Parameters:
Unit purchase price, delivery delay risk probability, defect rate, Industry 4.0 technological readiness score, carbon footprint, supplier production capacities

### Output Parameters:
Supplier performance scores, optimal order allocation volume (Qij), purchasing and delay penalty costs, network digital maturity rating

---

## 📊 Empirical Findings & Benchmark Results
Decreases total purchasing costs by 11.4%, lowers supplier delivery delay risk by 34.7%, and elevates average network Industry 4.0 capability from 2.4/5.0 to 4.1/5.0

---

## 🏗️ Implementation & Architectural Architecture
Mathematical MINLP formulated in GAMS using CPLEX and BARON solvers; multi-criteria decision phase coded in Python for fuzzy triangular matrix computations.

---

## ⚠️ Research Gaps & Identified Limitations
Expert judgment subjectivity during Fuzzy BWM comparisons; static evaluation of I4.0 readiness without modeling dynamic supplier technology evolution.

---

## 🔗 Network Graph Connections
### Connected Autonomous Agents
- [[Procurement & Sourcing Agent]]
- [[Supply Chain Risk & Resilience Agent]]

### Connected Methods & Algorithms
- [[Multi-Criteria Decision Making (Fuzzy BWM & TOPSIS)]]

### Connected Benchmark Datasets
- [[Dunnhumby Complete Journey Dataset]]

### Evaluated Performance Metrics
- [[Logistics & Transportation Metrics (Latency, Utilization, Cost)]]
- [[Risk & Resilience Metrics (TTR, Vulnerability Index, Disruption Absorption)]]

### Critical Research Gaps
- [[Autonomous Multi-Agent Conflict Resolution Gap]]
