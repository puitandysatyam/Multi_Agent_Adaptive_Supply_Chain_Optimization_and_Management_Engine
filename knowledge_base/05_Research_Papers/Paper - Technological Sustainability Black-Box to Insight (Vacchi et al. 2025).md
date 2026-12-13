---
title: "Paper - Technological Sustainability Black-Box to Insight (Vacchi et al. 2025)"
authors: "Marco Vacchi, Davide Settembre-Blundo, Luca Iattici, Anna Maria Ferrari, Roberto Rosa"
year: 2025
journal: "Supply Chain Analytics (Vol 9, Article 100081)"
publication: "Elsevier (ScienceDirect)"
doi: "https://doi.org/10.1016/j.sca.2025.100081"
tags: [paper, research, supply-chain, review]
type: paper
---

# Paper - Technological Sustainability Black-Box to Insight (Vacchi et al. 2025)

## 📌 Bibliographic Metadata
- **Authors:** Marco Vacchi, Davide Settembre-Blundo, Luca Iattici, Anna Maria Ferrari, Roberto Rosa
- **Publication Year:** 2025
- **Journal / Venue:** Supply Chain Analytics (Vol 9, Article 100081)
- **Publisher / Model:** Elsevier (ScienceDirect)
- **Institutional Location:** University of Modena and Reggio Emilia (UNIMORE), Reggio Emilia & Modena, Italy
- **Article DOI / Link:** [https://doi.org/10.1016/j.sca.2025.100081](https://doi.org/10.1016/j.sca.2025.100081)
- **Code & Repository:** Python analysis scripts and SHAP explanation notebooks shared on GitHub
- **Dataset Source:** Primary industrial telemetry from Italian ceramic manufacturing cluster (Sassuolo district)

---

## 🔬 Dataset & Data Points
15,800 production batch telemetry records from ceramic tile manufacturing plants (2018-2023)

---

## 🛠️ Methodological Approach
Integration of Life Cycle Assessment (LCA - ISO 14040), Random Forest Regression, and Explainable AI (XAI) using SHapley Additive exPlanations (SHAP)

---

## 📥 Input & Output Parameter Schema
### Input Parameters:
Kiln firing temperatures, natural gas consumption (Nm3), electricity usage (kWh), raw material mineral composition (clay, feldspar), transport distances

### Output Parameters:
Carbon footprint (kg CO2 eq/m2), cumulative energy demand (MJ), SHAP global importance values, localized sustainability optimization pathways

---

## 📊 Empirical Findings & Benchmark Results
Explainable machine learning model achieved R2 = 0.962 in predicting environmental impact; SHAP analysis revealed kiln thermal recovery efficiency as the dominant driver (44% impact), guiding process adjustments that cut emissions by 14.7%

---

## 🏗️ Implementation & Architectural Architecture
SimaPro software used for ISO-standard LCA inventory modeling; Python shap and scikit-learn packages utilized for machine learning feature attribution and tree explanations.

---

## ⚠️ Research Gaps & Identified Limitations
High sensor instrumentation cost for collecting granular thermal and chemical emissions telemetry; model tailored specifically to ceramic and tile manufacturing.

---

## 🔗 Network Graph Connections
### Connected Autonomous Agents
- [[Sustainability & Circular Economy Agent]]
- [[Manufacturing & Scheduling Agent]]

### Connected Methods & Algorithms
- [[Explainable AI (SHAP) & Life Cycle Assessment (LCA)]]

### Connected Benchmark Datasets
- [[Manufacturing Tile LCA Energy Dataset]]

### Evaluated Performance Metrics
- [[Sustainability & ESG Metrics (Emissions, Circularity Index)]]

### Critical Research Gaps
- [[Synthetic Sensor Data & Hardware Validation Gap]]
