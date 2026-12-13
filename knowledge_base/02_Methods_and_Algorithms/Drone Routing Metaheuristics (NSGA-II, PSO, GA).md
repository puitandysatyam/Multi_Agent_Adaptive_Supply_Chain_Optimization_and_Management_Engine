---
title: Drone Routing Metaheuristics (NSGA-II, PSO, GA)
tags: [method, metaheuristics, nsga-ii, pso, drones, optimization]
type: method
---

# Drone Routing Metaheuristics (NSGA-II, PSO, GA)

Metaheuristics provide Pareto-optimal solutions for NP-hard routing problems with non-linear battery depletion, aerodynamic drag, and recharging constraints.

## Non-dominated Sorting Genetic Algorithm II (NSGA-II)
- Computes non-dominated Pareto frontiers for conflicting objectives (mission latency vs. battery consumption).
- Crowding distance sorting ensures solution diversity along the Pareto frontier.
- Fast non-dominated sorting reduces computational complexity to $\mathcal{O}(M N^2)$.

---
## Connected Nodes
- **Agents**: [[Drone Delivery Agent]], [[Logistics & Vehicle Routing Agent]], [[Manufacturing & Scheduling Agent]]
- **Datasets**: [[IIT Drone Routing Benchmark]]
- **Key Papers**:
  - [[Paper - Drone Routing Metaheuristics (Lakhwani & Sinjana 2025)]]
  - [[Paper - Multi-Algorithm Inventory Optimization (Zabraoui et al. 2025)]]
  - [[Paper - Multi-Objective FMS Optimization (Mahmud & Chakrabortty 2025)]]
