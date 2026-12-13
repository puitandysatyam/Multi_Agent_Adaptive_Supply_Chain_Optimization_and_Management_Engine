---
title: Synthetic Supply Chain Dataset Generator
tags: [dataset, synthetic, supply-chain, data-generation, reference]
type: dataset
---
# Synthetic Supply Chain Dataset Generator

## Overview
Generates a realistic 730-day multi-echelon supply chain dataset (9 tables) imitating real enterprise ERP/WMS/TMS flows. No sine waves; uses empirical demand patterns (weekday/weekend, monthly seasonality, trend, Poisson overdispersed noise, promo spikes), gamma-distributed lead times with disruption delays, and (s,Q)-style inventory.

## Script
data/generate_supply_chain.py -> data/supply_chain/*.csv

## Tables (9)
suppliers, warehouses, retailers, products, demand, inventory, procurement_orders, shipments, disruptions.

## Generation Logic
- Demand: base per SKU/retailer * weekday mult * monthly mult * trend * promo (8% days +40%) + Poisson noise.
- Lead times: gamma(shape=2, scale=lt/2) + disruption severity*3 days.
- Inventory: daily (s,Q)-style with receipts from shipments.
- Disruptions: 15-24 random events (supplier_delay, port_congestion, demand_spike, warehouse_outage).

## Citations
- AWS Supply Chain Data Model. https://docs.aws.amazon.com/aws-supply-chain/latest/userguide/data-model-asc.html
- Amazon Science - inventory planning. https://www.amazon.science/latest-news/the-evolution-of-amazons-inventory-planning-system
- Olist Brazilian E-Commerce (Kaggle). https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce
- Yang et al. 2025 (MARIOD), Rahman et al. 2025, Sheikh et al. 2025.

## Connected Nodes
- [[Real-World Supply Chain Data Architecture (ERP, WMS, TMS)]]
- [[Demand Forecasting Agent]]
- [[Architecture_Decision_Log]]
- [[UCI Online Retail Dataset]]
