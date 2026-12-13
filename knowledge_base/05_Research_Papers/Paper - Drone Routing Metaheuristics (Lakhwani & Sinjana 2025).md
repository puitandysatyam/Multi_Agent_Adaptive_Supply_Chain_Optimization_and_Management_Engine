---
title: "Paper - Drone Routing Metaheuristics (Lakhwani & Sinjana 2025)"
authors: "Tejinder Singh Lakhwani, Yerasani Sinjana"
year: 2025
journal: "Supply Chain Analytics (Vol 9, Article 100099)"
publication: "Elsevier (ScienceDirect)"
doi: "https://doi.org/10.1016/j.sca.2025.100099"
tags: [paper, research, supply-chain, review]
type: paper
---

# Paper - Drone Routing Metaheuristics (Lakhwani & Sinjana 2025)

## 📌 Bibliographic Metadata
- **Authors:** Tejinder Singh Lakhwani, Yerasani Sinjana
- **Publication Year:** 2025
- **Journal / Venue:** Supply Chain Analytics (Vol 9, Article 100099)
- **Publisher / Model:** Elsevier (ScienceDirect)
- **Institutional Location:** School of Management and Entrepreneurship, Indian Institute of Technology (IIT) Jodhpur, India
- **Article DOI / Link:** [https://doi.org/10.1016/j.sca.2025.100099](https://doi.org/10.1016/j.sca.2025.100099)
- **Code & Repository:** Simulation scripts and Pareto datasets published on Zenodo and GitHub
- **Dataset Source:** Spatial GIS coordinates of rural healthcare centers in Rajasthan, India

---

## 🔬 Dataset & Data Points
35 remote healthcare center nodes, 5 drone charging stations, 500 simulated medical flight missions under variable wind velocities

---

## 🛠️ Methodological Approach
Multi-Objective Metaheuristics: NSGA-II, Multi-Objective Particle Swarm Optimization (MO-PSO), and Variable Neighborhood Search (VNS)

---

## 📥 Input & Output Parameter Schema
### Input Parameters:
Emergency delivery priority (blood, anti-venom, vaccines), payload weight (kg), battery discharge rate (kWh/km), wind speed/direction, recharging hub coordinates, no-fly zones

### Output Parameters:
Pareto-optimal flight trajectories, battery recharging schedule, medical delivery latency, fleet energy consumption (kWh), operational flight cost

---

## 📊 Empirical Findings & Benchmark Results
NSGA-II discovered 42 non-dominated Pareto solutions; slashed emergency medical delivery time by 41.2% vs road ambulances; achieved 17.8% battery energy savings via altitude-aware trajectory smoothing

---

## 🏗️ Implementation & Architectural Architecture
Formulated as Multi-Objective Vehicle Routing Problem with Time Windows and Recharging (MO-VRPTW-R); simulated in Python using NumPy and Shapely spatial geometry.

---

## ⚠️ Research Gaps & Identified Limitations
Assumes static wind fields without micro-turbulence or thunderstorm disruptions; lacks collision avoidance protocols for dense multi-drone shared airspace.

---

## 🔗 Network Graph Connections
### Connected Autonomous Agents
- [[Drone Delivery Agent]]
- [[Logistics & Vehicle Routing Agent]]

### Connected Methods & Algorithms
- [[Drone Routing Metaheuristics (NSGA-II, PSO, GA)]]

### Connected Benchmark Datasets
- [[IIT Drone Routing Benchmark]]

### Evaluated Performance Metrics
- [[Logistics & Transportation Metrics (Latency, Utilization, Cost)]]

### Critical Research Gaps
- [[Computational Scalability & Edge Deployment Gap]]
