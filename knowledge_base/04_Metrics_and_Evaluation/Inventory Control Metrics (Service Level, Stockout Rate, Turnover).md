---
title: Inventory Control Metrics (Service Level, Stockout Rate, Turnover)
tags: [metrics, inventory, service-level, stockout, turnover]
type: metric
---

# Inventory Control Metrics (Service Level, Stockout Rate, Turnover)

Evaluates operational efficiency and stock availability across multi-echelon networks.

## Metrics Breakdown
1. **Customer Service Level (Fill Rate)**:
   $$\text{Service Level} = \frac{\sum_{t=1}^T \min(D_t, I_t)}{\sum_{t=1}^T D_t} \times 100\%$$
2. **Stockout Rate**: Frequency of stock depletion events relative to total fulfillment cycles.
3. **Average Inventory Held**: Mean inventory volume stored across distribution centers and store backrooms.
4. **Inventory Turnover Ratio**:
   $$\text{Turnover Ratio} = \frac{\text{Cost of Goods Sold (COGS)}}{\text{Average Inventory Value}}$$

---
## Connected Agents & Papers
- **Agents**: [[Inventory Optimization Agent]], [[Pricing & Revenue Management Agent]]
- **Benchmark Leader**: [[Paper - MARIOD Multi-Agent Reinforcement Learning (Yang et al. 2025)]] (Service Level: 96.5%, Stockout Rate: 3.5%, Turnover: 14.3)
