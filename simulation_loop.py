"""Multi-Agent Supply Chain Simulation Loop (daily step, no SimPy dependency).

Orchestrates Demand -> Inventory -> Procurement via Coordinator.
Uses the synthetic supply-chain dataset (data/supply_chain/) as the environment.
SimPy can be swapped in later as the discrete-event backend (ADR-003).

Run: python simulation_loop.py
"""

import os
import sys
import types
import pandas as pd

# Ensure the inventory agent wrapper module has pandas available for maybe_auto_retrain.
import agents.inventory_agent as _inv_mod
_inv_mod.pd = pd

# Procurement feature engineering
_PROC_SRC = os.path.join("4th_year_project_Procurement_Agent", "src")
if _PROC_SRC not in sys.path:
    sys.path.insert(0, _PROC_SRC)
import pandas as pd
import numpy as np

# Inventory upstream module imports a PyTorch deep backend that may be absent
# in this environment. Provide a minimal stand-in so the histgb backend (and
# its saved model bundle) can still be imported and used.
_fake_deep = types.ModuleType("deep_multitask_agent")


class _DeepInventoryPredictor:
    pass


_fake_deep.DeepInventoryPredictor = _DeepInventoryPredictor
sys.modules.setdefault("deep_multitask_agent", _fake_deep)
sys.modules.setdefault("src.deep_multitask_agent", _fake_deep)

from agents.coordinator import Coordinator
from agents.demand_agent import DemandAgent
from agents.inventory_agent import InventoryAgent, AutoRetrainConfig
from agents.procurement_agent import ProcurementAgent
from adapters import to_demand_input, to_inventory_input, to_procurement_input
from agents.perishable_decay import (
    prepare_warehouse_states_with_perishables,
    add_spoilage_cost_to_milp,
    DEFAULT_PERISHABLE_PARAMS,
)

DATA_DIR = "data/supply_chain"
N_DAYS = 300

def load_env():
    demand_raw = pd.read_csv(os.path.join(DATA_DIR, "demand.csv"))
    inventory_raw = pd.read_csv(os.path.join(DATA_DIR, "inventory.csv"))
    proc_raw = pd.read_csv(os.path.join(DATA_DIR, "procurement_orders.csv"))

    demand = to_demand_input(
        demand_raw,
        mapping={
            "date": "date",
            "sku_id": "sku_id",
            "store_or_region": "region",
            "quantity_sold": "qty_sold",
            "unit_price": "unit_price",
            "is_promo": "is_promo",
        },
    )
    inventory = to_inventory_input(inventory_raw)
    proc = to_procurement_input(proc_raw)

    # Rich feature datasets built directly from supply_chain/ (single source of truth).
    inv_raw = pd.read_csv("data/supply_chain/inventory.csv")
    demand_raw2 = pd.read_csv("data/supply_chain/demand.csv")
    warehouses_raw = pd.read_csv("data/supply_chain/warehouses.csv")
    products_raw = pd.read_csv("data/supply_chain/products.csv")
    suppliers_raw = pd.read_csv("data/supply_chain/suppliers.csv")
    proc_orders_raw = pd.read_csv("data/supply_chain/procurement_orders.csv")
    shipments_raw = pd.read_csv("data/supply_chain/shipments.csv")
    disruptions_raw = pd.read_csv("data/supply_chain/disruptions.csv")

    # Build inventory rich frame from supply_chain
    daily_dem = demand_raw2.groupby(["date", "sku_id"], as_index=False).agg(daily_demand=("qty_sold", "sum"))
    inv_rich = inv_raw.merge(warehouses_raw, on="warehouse_id", how="left")
    inv_rich = inv_rich.merge(daily_dem, on=["date", "sku_id"], how="left")
    inv_rich["daily_demand"] = inv_rich["daily_demand"].fillna(0)
    inv_rich = inv_rich.sort_values(["warehouse_id", "sku_id", "date"]).reset_index(drop=True)
    inv_rich["beginning_inventory"] = inv_rich.groupby(["warehouse_id", "sku_id"])["on_hand"].shift(1).fillna(inv_rich["on_hand"])
    inv_rich["ending_inventory"] = inv_rich["on_hand"]
    inv_rich["in_transit_inventory"] = inv_rich["in_transit"]
    inv_rich["incoming_replenishment"] = inv_rich["in_transit"].shift(1).fillna(0)
    inv_rich["warehouse_capacity"] = inv_rich["capacity"]
    inv_rich["unit_holding_cost"] = inv_rich["holding_mult"] * 0.5
    inv_rich["stockout_penalty_cost"] = inv_rich["stockout_pen"]
    inv_rich["ordering_cost"] = 50.0
    inv_rich["lead_time_days"] = inv_rich["base_lt"]
    g = inv_rich.groupby(["warehouse_id", "sku_id"])["daily_demand"]
    inv_rich["demand_volatility_index"] = g.transform(lambda s: s.rolling(14, min_periods=1).std() / (s.rolling(14, min_periods=1).mean() + 1e-4))
    inv_rich["supply_disruption_signal"] = 0.0
    for _, d in disruptions_raw.iterrows():
        mask = (pd.to_datetime(inv_rich["date"]) >= pd.to_datetime(d["start_date"])) & (pd.to_datetime(inv_rich["date"]) <= pd.to_datetime(d["end_date"]))
        inv_rich.loc[mask, "supply_disruption_signal"] = d["severity"]
    inv_rich["target_safety_stock"] = inv_rich["safety_stock"]
    inv_rich["is_stockout_risk"] = (inv_rich["on_hand"] < inv_rich["safety_stock"]).astype(int)
    inv_rich["inventory_regime"] = inv_rich.apply(lambda r: 2 if r["on_hand"] < r["safety_stock"]*0.5 else (1 if r["on_hand"] < r["safety_stock"] else 0), axis=1)
    inv_rich["date"] = pd.to_datetime(inv_rich["date"])
    inv_rich["day_of_week"] = inv_rich["date"].dt.dayofweek
    inv_rich["month"] = inv_rich["date"].dt.month
    inv_rich["is_weekend"] = (inv_rich["day_of_week"] >= 5).astype(int)
    inv_rich["storage_utilization"] = inv_rich["on_hand"] / inv_rich["warehouse_capacity"]
    inv_rich["days_of_supply"] = inv_rich["on_hand"] / (inv_rich["daily_demand"] + 1e-4)

    # Build procurement rich frame from supply_chain
    proc_raw = proc_orders_raw.merge(suppliers_raw, on="supplier_id", how="left", suffixes=("", "_sup"))
    proc_raw = proc_raw.merge(shipments_raw, on="order_id", how="left")
    proc_rich = pd.DataFrame({
        "date": pd.to_datetime(proc_raw["order_date"]).dt.strftime("%Y-%m-%d"),
        "day_of_week": pd.to_datetime(proc_raw["order_date"]).dt.dayofweek,
        "month": pd.to_datetime(proc_raw["order_date"]).dt.month,
        "is_weekend": (pd.to_datetime(proc_raw["order_date"]).dt.dayofweek >= 5).astype(int),
        "supplier_id": proc_raw["supplier_id"],
        "warehouse_id": proc_raw["warehouse_id"],
        "sku_id": proc_raw["sku_id"],
        "order_qty": proc_raw["qty"],
        "order_quantity": proc_raw["qty"],
        "unit_cost": proc_raw["cost_mult"] * 10,
        "promised_lt": proc_raw["promised_lt"],
        "actual_lt": proc_raw["actual_lt"],
        "actual_lead_time": proc_raw["actual_lt"],
        "delay_days": proc_raw["actual_lt"] - proc_raw["promised_lt"],
        "is_delayed": (proc_raw["actual_lt"] > proc_raw["promised_lt"]).astype(int),
        "supplier_capacity": proc_raw["capacity"],
        "supplier_reliability": 1 - proc_raw["port_sens"],
        "moq": proc_raw["moq"],
        "fixed_order_cost": proc_raw["fixed_cost"],
        "port_sensitivity": proc_raw["port_sens"],
        "port_congestion_index": 0.3,
        "supplier_utilization": 0.7,
        "supply_shock_signal": 0.0,
        "weather_risk_index": 0.2,
        "demand_volatility_index": 0.3,
        "supply_disruption_signal": 0.0,
        "urgency_flag": 0,
    })
    proc_rich["date"] = pd.to_datetime(proc_rich["date"])

    # Align rich dataset dates to the synthetic simulation timeline by index.
    synth_dates = sorted(pd.to_datetime(demand["date"]).unique())
    for rich_df in (inv_rich, proc_rich):
        rich_df["date"] = pd.to_datetime(rich_df["date"])
    rich_inv_dates = sorted(inv_rich["date"].unique())
    rich_proc_dates = sorted(proc_rich["date"].unique())
    inv_date_map = dict(zip(rich_inv_dates, synth_dates[: len(rich_inv_dates)]))
    proc_date_map = dict(zip(rich_proc_dates, synth_dates[: len(rich_proc_dates)]))
    inv_rich["date"] = inv_rich["date"].map(inv_date_map)
    proc_rich["date"] = proc_rich["date"].map(proc_date_map)
    for rich_df in (inv_rich, proc_rich):
        rich_df["date"] = pd.to_datetime(rich_df["date"])
        rich_df["day_of_week"] = rich_df["date"].dt.dayofweek
        rich_df["month"] = rich_df["date"].dt.month
        rich_df["is_weekend"] = (rich_df["day_of_week"] >= 5).astype(int)

    return demand, inventory, proc, inv_rich, proc_rich


def main():
    demand_df, inv_df, proc_df, inv_rich, proc_rich = load_env()
    skus = sorted(demand_df["sku_id"].unique())
    warehouses = sorted(inv_df["warehouse_id"].unique())

    demand_agent = DemandAgent()
    inventory_agent = InventoryAgent(auto_retrain_config=AutoRetrainConfig(test_days=20, min_samples_for_retrain=20, retrain_cooldown_days=1))
    procurement_agent = ProcurementAgent()
    try:
        procurement_agent._agent.load("models/procurement_agent")
    except Exception:
        pass
    coord = Coordinator()
    coord.register(demand_agent)
    coord.register(inventory_agent)
    coord.register(procurement_agent)

    # Ensure upstream inventory agent (and optimizer) is loaded.
    inventory_agent._ensure_agent()
    # Perishable integration: wrap optimizer so warehouse states are perishable-adjusted
    # and spoilage cost is added to the MILP objective.
    opt = inventory_agent._agent.optimizer
    base_opt = opt.optimize_replenishment

    def prepared_optimize(warehouse_states):
        for w in warehouse_states:
            if "sku_id" not in w or w.get("sku_id") is None:
                w["sku_id"] = getattr(inventory_agent, "_current_sku", None)
        ws = prepare_warehouse_states_with_perishables(
            list(warehouse_states), DEFAULT_PERISHABLE_PARAMS
        )
        return base_opt(ws)

    opt.optimize_replenishment = prepared_optimize

    add_spoilage_cost_to_milp(opt, [], DEFAULT_PERISHABLE_PARAMS)

    _spoilage_opt = opt.optimize_replenishment

    def _final_opt(warehouse_states):
        for w in warehouse_states:
            if w.get("sku_id") is None:
                w["sku_id"] = getattr(inventory_agent, "_current_sku", None)
        return _spoilage_opt(warehouse_states)

    opt.optimize_replenishment = _final_opt

    dates = sorted(demand_df["date"].unique())[77 : 77 + N_DAYS]

    metrics = {"service_level": [], "cost": [], "spoilage": [], "drift_count": 0, "retrain_events": []}

    for day in dates:
        rday = pd.to_datetime(day)
        for sku in skus:
            # Demand features from demand history (adapter output).
            demand_subset = demand_df[
                (demand_df["sku_id"] == sku) & (demand_df["date"] <= rday)
            ].tail(14)
            hist_qty = demand_subset["quantity_sold"] if len(demand_subset) else pd.Series([10.0])
            avg = float(hist_qty.mean()) if len(hist_qty) else 10.0
            row_feat = {
                "lag_1": float(hist_qty.iloc[-1]) if len(hist_qty) else avg,
                "lag_7": float(hist_qty.iloc[-7]) if len(hist_qty) >= 7 else avg,
                "lag_14": float(hist_qty.iloc[0]) if len(hist_qty) >= 14 else avg,
                "roll_mean_7": float(hist_qty.tail(7).mean()) if len(hist_qty) else avg,
                "roll_std_7": float(hist_qty.tail(7).std()) if len(hist_qty) >= 2 else 1.0,
                "roll_mean_14": float(hist_qty.mean()) if len(hist_qty) else avg,
                "roll_std_14": float(hist_qty.std()) if len(hist_qty) >= 2 else 1.0,
                "dow_sin": 0.0,
                "dow_cos": 1.0,
                "regime_z": (float(hist_qty.iloc[-1]) - float(hist_qty.mean())) / (float(hist_qty.std()) + 1e-4) if len(hist_qty) >= 2 else 0.0,
            }
            feat_row = pd.Series(row_feat)
            features_df = pd.DataFrame([row_feat])

            # Inventory raw frame (>=14 days history) for this SKU.
            inv_frame = inv_rich[
                (inv_rich["sku_id"] == sku)
                & (pd.to_datetime(inv_rich["date"]) <= rday)
            ].copy()
            inv_frame = inv_frame[
                pd.to_datetime(inv_frame["date"]) >= rday - pd.Timedelta(days=90)
            ].copy()
            inv_frame["date"] = pd.to_datetime(inv_frame["date"])
            # Procurement raw frame (>=14 days history), all SKUs for one-hot completeness.
            proc_frame = proc_rich[
                (pd.to_datetime(proc_rich["date"]) <= rday)
            ].copy()
            proc_frame = proc_frame[
                pd.to_datetime(proc_frame["date"]) >= rday - pd.Timedelta(days=90)
            ].copy()
            proc_frame["date"] = pd.to_datetime(proc_frame["date"])
            import sys
            # Temporarily ensure procurement src is first
            proc_src = "src/procurement"
            if proc_src not in [p.replace(chr(92), "/") for p in sys.path]:
                sys.path.insert(0, proc_src)
            # Clear cached features
            if "features" in sys.modules:
                del sys.modules["features"]
            from features import create_features as _proc_create_features
            proc_frame = _proc_create_features(proc_frame)

            inventory_agent._current_sku = sku

            sim_state = {
                "date": day,
                "sku_id": sku,
                "warehouse_id": None,
                "required_qty": int(avg * 7),
                "demand_regime": "Normal",
                "feature_row": feat_row,
                "features": features_df,
                "feature_df": proc_frame,
                "inventory_df": inv_frame,
            }

            # Inventory agent expects the engineered frame via sim_state features.
            sim_state["features"] = inv_frame
            sim_state["inventory_df"] = inv_frame

            decision = coord.run_cycle(sim_state)


            inv_raw = inventory_agent.last_analysis or {}
            milp_plan = inv_raw.get("milp_optimal_plan", {}) if isinstance(inv_raw, dict) else {}

            spoilage_val = milp_plan.get("total_spoilage_cost", 0.0)
            total_cost = milp_plan.get("total_cost_usd", 0.0)
            svc = milp_plan.get("expected_service_level_pct", 0.0)

            metrics["cost"].append(float(total_cost or 0.0))
            metrics["spoilage"].append(float(spoilage_val or 0.0))
            metrics["service_level"].append(float(svc or 0.0))

            # Drift monitoring + auto-retrain per warehouse (guarded).
            try:
                risk_cards = inv_raw.get("warehouse_risk_predictions", []) if isinstance(inv_raw, dict) else []

                def find_card(wh):
                    for c in risk_cards:
                        if str(c.get("warehouse_id")) == str(wh):
                            return c
                    return risk_cards[0] if risk_cards else {}

                for wh in warehouses:
                    actual_ss_row = inv_df[
                        (inv_df["warehouse_id"] == wh)
                        & (inv_df["sku_id"] == sku)
                        & (pd.to_datetime(inv_df["date"]) == rday)
                    ]
                    actual_ss = 100.0
                    if len(actual_ss_row):
                        actual_ss = float(actual_ss_row.iloc[0].get("safety_stock", 100.0))

                    card = find_card(wh)
                    pred_p50 = float(card.get("predicted_ss_p50", 0.0)) if isinstance(card, dict) else 0.0

                    drift = inventory_agent._agent.check_concept_drift(
                        actual_ss, pred_p50, warehouse_id=wh, sku_id=sku
                    )
                    if drift.get("drift_detected"):
                        metrics["drift_count"] += 1
                        full_inv_frame = inv_rich[
                            (pd.to_datetime(inv_rich["date"]) <= rday)
                        ].copy()
                        full_inv_frame["date"] = pd.to_datetime(full_inv_frame["date"])
                        retrain = inventory_agent.maybe_auto_retrain(
                            drift, {"date": day, "sku_id": sku}, full_inv_frame
                        )
                        print(f"RETRAIN_RESULT: {retrain}")
                        if retrain and retrain.get("retrain_triggered"):
                            metrics["retrain_events"].append(retrain)
                            print(f"RETRAIN: {retrain}")
                # Record raw data for retraining buffer from actual inv_rich row
                raw_rows = inv_rich[
                    (inv_rich["sku_id"] == sku)
                    & (pd.to_datetime(inv_rich["date"]) == rday)
                    & (inv_rich["warehouse_id"] == wh)
                ]
                if len(raw_rows) > 0:
                    raw_row = raw_rows.iloc[0].to_dict()
                    raw_row["date"] = str(raw_row["date"])[:10]
                    inventory_agent.record_sample_for_retrain(raw_row)
            except Exception as _e:
                print("DRIFT_ERR", repr(_e))

            # Procurement allocations from decision.
            proc_allocs = decision.get("procurement", {}).get("allocations", [])

            print(
                f"{day} {sku}: regime={decision.get('regime')} "
                f"P50={decision.get('demand', {}).get('P50')} "
                f"reorder={decision.get('inventory', {}).get('reorder_qty')} "
                f"proc_allocs={proc_allocs} "
                f"conflict={decision.get('conflict_resolved')} "
                f"spoilage={spoilage_val}"
            )
            if drift.get("drift_detected"):
                print(f"  DRIFT ALERT {sku}/{wh}: {drift}")

    print("\n=== Summary ===")
    print(f"Days: {len(dates)} SKUs: {len(skus)} Warehouses: {len(warehouses)}")
    print(f"Avg service level: {np.mean(metrics['service_level']) if metrics['service_level'] else 0:.2f}")
    print(f"Avg cost: {np.mean(metrics['cost']) if metrics['cost'] else 0:.2f}")
    print(f"Avg spoilage: {np.mean(metrics['spoilage']) if metrics['spoilage'] else 0:.2f}")
    print(f"Drift alerts: {metrics['drift_count']}")
    print(f"Retrain events: {len(metrics['retrain_events'])}")


if __name__ == "__main__":
    main()
