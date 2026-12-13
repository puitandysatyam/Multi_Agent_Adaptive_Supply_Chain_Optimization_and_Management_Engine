---
title: Real-World Supply Chain Data Architecture (ERP, WMS, TMS)
tags: [data-architecture, erp, wms, tms, supply-chain, reference]
type: method
---
# Real-World Supply Chain Data Architecture (ERP, WMS, TMS)

## Overview
Enterprise supply chain data is split across three systems that feed a unified data lake (AWS Supply Chain model):
- ERP (orders, POs, suppliers, customers, invoices) - transactional source of truth.
- WMS (warehouse inventory levels, movements, reorder points).
- TMS (shipments, carriers, routes, lead times, freight costs).

## Citations
- AWS Supply Chain Data Model. https://docs.aws.amazon.com/aws-supply-chain/latest/userguide/data-model-asc.html
- AWS Supply Chain transactional data. https://docs.aws.amazon.com/aws-supply-chain/latest/userguide/transactional.html
- Amazon Science - evolution of inventory planning. https://www.amazon.science/latest-news/the-evolution-of-amazons-inventory-planning-system
- Amazon supply chain data architecture. https://deprep.substack.com/p/redesigning-amazons-supply-chain
- Manhattan Associates - TMS-WMS integration. https://www.manh.com/our-insights/resources/articles/how-tms-integration-wms-drives-supply-chain-efficiency
- Rootstock - ERP vs TMS vs WMS. https://www.rootstock.com/cloud-erp-blog/supply-chain-execution-how-erp-and-tms-work-together/

## Canonical 9-Table Schema
suppliers, warehouses, retailers, products, demand, inventory, procurement_orders, shipments, disruptions.

## Connected Nodes
- [[Demand Forecasting Agent]]
- [[Architecture_Decision_Log]]
- [[UCI Online Retail Dataset]]
