---
title: Fractional Packing & 3D Bin Packing Algorithms
tags: [method, packing, knapsack, vehicle-loading, optimization]
type: method
---

# Fractional Packing & 3D Bin Packing Algorithms

Optimizes physical container, truck, and cargo space allocation under rigid weight, volume, and hazardous segregation constraints.

## Fractional Knapsack Formulation in Reverse Logistics
Unlike discrete items, healthcare biohazard waste bins and bulk liquid consignments allow fractional loading to maximize payload utilization:
$$\max \sum_{i=1}^N v_i x_i \quad \text{s.t.} \quad \sum_{i=1}^N w_i x_i \le W_{\max}, \quad 0 \le x_i \le 1$$
When coupled with DRL vehicle routing, payload utilization jumps from **74% to 93%**, preventing dangerous waste backlog at hospital clinics.

---
## Connected Nodes
- **Agents**: [[Logistics & Vehicle Routing Agent]], [[Sustainability & Circular Economy Agent]]
- **Datasets**: [[Healthcare Waste Logistics Dataset]]
- **Key Papers**:
  - [[Paper - DRL and Fractional Packing in Healthcare Waste (Khallaf et al. 2025)]]
