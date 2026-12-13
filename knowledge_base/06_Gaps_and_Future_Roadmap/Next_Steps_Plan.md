---
title: Next Steps Plan
tags: [roadmap, next-steps, prioritized]
type: plan
---

# Next Steps Plan

Prioritized roadmap grounded in the current implementation status and cited literature.

## P0 — Wire data flow ✅ (DONE)

1. ~~Fix `simulation_loop.py` feature schema mismatches and missing `feature_df`; route raw CSV through `adapters/`.~~
   - ✅ Fixed: raw data buffer for retraining, feature_row passed to demand agent, regime_z computed dynamically
   - Literature: ADR-002 (raw business input schema).
2. Persist evaluation metrics (MAPE/RMSE/sMAPE/CRPS, service level, stockout rate) per run.
   - ❌ Still open: no CSV/DB logging of results

## P1 — Activate implemented modules (PARTIAL)

3. Wire `Perishable DecaySimulator` into MILP (target-stock adjustment + spoilage cost) and simulation loop.
   - ⚠️ Partial: spoilage cost monkey-patch wired, but `adjust_target_stock_for_perishables` not called in MILP path
   - Literature: Vázquez-Serrano et al. 2025 (+26.8% profit, -38.2% spoilage).
4. Trigger `maybe_auto_retrain()` from drift monitoring in the simulation loop; validate >=10% MAE reduction.
   - ⚠️ Partial: drift monitoring wired, auto-retrain needs 60+ samples (currently ~29 days, triggers at day ~60+)
   - Literature: Innovation - Auto-Retraining on Concept Drift.

## P2 — Expand scope

5. Exercise multi-warehouse (WH_Central + others) end-to-end.
   - ✅ Done: 3 warehouses (WH_North, WH_South, WH_Central) exercised in simulation
6. Consume disruptions/shipments tables in simulation.
   - ❌ Still open: disruptions/shipments tables not yet consumed

## P3 — Research gaps (longer term)

7. Cold-start / zero-shot SKU generalization (transfer learning).
8. Multi-echelon stochastic lead times + reverse logistics (returns flow in MILP).
9. Autonomous multi-agent conflict resolution (game-theoretic arbitration).
10. Causal inference vs correlation (counterfactual evaluation).
11. Computational scalability & edge deployment (profiling, quantization).
12. LSTM temporal extractor (deferred — future upgrade note in vault).
13. SimPy discrete-event simulation integration (currently using pandas loop).
14. MARL extension (planned as future work per project status report).

## Out of scope

- Synthetic sensor data & hardware validation (no IoT hardware).
'''