---
title: Perishable Inventory Decay Dynamics
tags: [method, perishables, decay, differential-equations, pricing]
type: method
---

# Perishable Inventory Decay Dynamics

Models physical deterioration, quality decay, and spoilage of perishable goods (food produce, pharmaceuticals, chemicals) over continuous time horizons.

## Mathematical Formulation
Let $\theta$ represent the instantaneous decay rate:
$$\frac{dI(t)}{dt} + \theta I(t) = -D(p(t)), \quad 0 \le t \le T$$
Solving the differential equation yields the on-hand inventory trajectory:
$$I(t) = e^{-\theta t} \left( I_0 - \int_0^t D(p(u)) e^{\theta u} du \right)$$
Integrating this into dynamic pricing increases multi-echelon profitability by **26.8%** and cuts food spoilage waste by **38.2%**.

---
## Connected Nodes
- **Agents**: [[Pricing & Revenue Management Agent]], [[Inventory Optimization Agent]]
- **Key Papers**:
  - [[Paper - Perishable Inventory Pricing Dynamics (Vázquez-Serrano et al. 2025)]]

---

## Implementation Status (2026-12-13)

- **Status:** Module complete (`agents/perishable_decay.py`): ODE decay simulation, optimal cycle $T^*=\\sqrt{2K/(hD+wD\\theta)}$, MILP hooks (target-stock adjustment + spoilage cost). Pending wire-in to `simulation_loop.py` and MILP objective.
- **Literature:** Vázquez-Serrano et al. 2025 (+26.8% profit, -38.2% spoilage).
'''