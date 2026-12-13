---
title: Cold-Start & Zero-Shot SKU Generalization Gap
tags: [gap, cold-start, zero-shot, transfer-learning, forecasting]
type: gap
---

# Cold-Start & Zero-Shot SKU Generalization Gap

Existing deep forecasting and reinforcement learning frameworks discard newly introduced product SKUs by imposing strict minimum historical record thresholds (e.g., filtering for SKUs with $\ge 100$ transactions in Dunnhumby and Favorita).

## Key Research Vulnerabilities
- In fast-moving consumer goods (FMCG) and fashion eCommerce, up to 40% of catalog items are new introductions with zero historical sales.
- Current deep models fail to transfer cross-category attributes or zero-shot metadata embeddings to cold-start items.
- Risk of immediate stockouts or massive obsolete inventory markdowns for new product launches.

---
## Connected Agents & Papers
- **Agents**: [[Demand Forecasting Agent]], [[Inventory Optimization Agent]]
- **Key Papers**: [[Paper - MARIOD Multi-Agent Reinforcement Learning (Yang et al. 2025)]], [[Paper - Hybrid ML Demand Forecasting (Sheikh et al. 2025)]], [[Paper - Optimizing Inventory AI Forecasting (June 2025)]]

---

## Implementation Status (2026-12-13)

- **Status:** Not addressed. Only 3 trained SKUs (SKU_001/002/003); no zero-shot / transfer-learning path for new SKUs.
- **Action:** Future work; requires catalog-metadata embeddings and transfer learning.
'''