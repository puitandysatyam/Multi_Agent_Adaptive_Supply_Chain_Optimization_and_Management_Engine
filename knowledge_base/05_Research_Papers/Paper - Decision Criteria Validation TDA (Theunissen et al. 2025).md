---
title: "Paper - Decision Criteria Validation TDA (Theunissen et al. 2025)"
authors: "Frank Michael Theunissen, Shafiq Alam, Aymen Sajjad"
year: 2025
journal: "Supply Chain Analytics (Vol 9, Article 100093)"
publication: "Elsevier (ScienceDirect)"
doi: "https://doi.org/10.1016/j.sca.2025.100093"
tags: [paper, research, supply-chain, review]
type: paper
---

# Paper - Decision Criteria Validation TDA (Theunissen et al. 2025)

## 📌 Bibliographic Metadata
- **Authors:** Frank Michael Theunissen, Shafiq Alam, Aymen Sajjad
- **Publication Year:** 2025
- **Journal / Venue:** Supply Chain Analytics (Vol 9, Article 100093)
- **Publisher / Model:** Elsevier (ScienceDirect)
- **Institutional Location:** Massey Business School, Massey University, Auckland, New Zealand
- **Article DOI / Link:** [https://doi.org/10.1016/j.sca.2025.100093](https://doi.org/10.1016/j.sca.2025.100093)
- **Code & Repository:** Python topological data analysis workflow available on GitHub
- **Dataset Source:** Empirical supply chain performance database from Australasian manufacturing networks

---

## 🔬 Dataset & Data Points
45 supply chain performance indicators evaluated across 12 multinational manufacturing enterprises

---

## 🛠️ Methodological Approach
Topological Data Analysis (TDA), Persistent Homology, Graph Theoretical Centrality Analysis, Principal Component Validation

---

## 📥 Input & Output Parameter Schema
### Input Parameters:
Multi-criteria decision vectors (lead times, supplier reliability, environmental compliance, inventory costs, transport agility), metric correlation matrices

### Output Parameters:
Persistent Betti numbers (beta0, beta1), metric redundancy indices, validated core decision criteria set, topological persistence diagrams

---

## 📊 Empirical Findings & Benchmark Results
TDA successfully pruned 38% of redundant decision metrics without loss of decision fidelity; revealed hidden topological loops (beta1 features) causing contradictory supplier evaluations in traditional MCDM models

---

## 🏗️ Implementation & Architectural Architecture
Implemented in Python using GUDHI library for persistent simplicial complexes and NetworkX for graph centrality; point clouds embedded via Ripser.

---

## ⚠️ Research Gaps & Identified Limitations
High computational complexity of simplicial complex filtration for metric sets >100 variables; lack of intuitive interpretability for non-mathematical managers.

---

## 🔗 Network Graph Connections
### Connected Autonomous Agents
- [[Procurement & Sourcing Agent]]
- [[Quality Management Agent]]

### Connected Methods & Algorithms
- [[Topological Data Analysis & Graph Validation]]
- [[Multi-Criteria Decision Making (Fuzzy BWM & TOPSIS)]]

### Connected Benchmark Datasets
- [[Dunnhumby Complete Journey Dataset]]

### Evaluated Performance Metrics
- [[Risk & Resilience Metrics (TTR, Vulnerability Index, Disruption Absorption)]]

### Critical Research Gaps
- [[Autonomous Multi-Agent Conflict Resolution Gap]]
