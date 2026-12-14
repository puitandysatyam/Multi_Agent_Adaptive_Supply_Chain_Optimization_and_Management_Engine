"""Multi-Agent Supply Chain Simulation Loop (daily step, closed-loop).

Orchestrates Demand -> Inventory -> Procurement via Coordinator.
Uses the synthetic supply-chain dataset (data/supply_chain/) as the environment.

Closed-loop: live on_hand per (warehouse, sku) is decremented by fulfilled
demand + spoilage and incremented by arriving procurement orders. In-transit
orders track supplier lead times. Honest service level, stockouts, and cost.

Run: python simulation_loop.py
Baseline comparison: python simulation_loop.py --baseline
"""
import os
import sys
import types
import math
import argparse
import pandas as pd
import numpy as np

# Ensure the inventory agent wrapper module has pandas available.
import agents.inventory_agent as _inv_mod
_inv_mod.pd = pd

# Inventory upstream module imports a PyTorch deep backend that may be absent.
_fake_deep = types.ModuleType("deep_multitask_agent")


class _DeepInventoryPredictor:
    pass


_fake_deep.DeepInventoryPredictor = _DeepInventoryPredictor
sys.modules.setdefault("deep_multitask_agent", _fake_deep)
sys.modules.setdefault("src.deep_multitask_agent", _fake_deep)

# Procurement feature engineering (import once, clean alias).
from src.procurement.features import create_features as _proc_create_features

from agents.coordinator import Coordinator
from agents.demand_agent import DemandAgent
from agents.inventory_agent import InventoryAgent, AutoRetrainConfig
from agents.procurement_agent import ProcurementAgent
from adapters import to_demand_input, to_inventory_input, to_procurement_input
from agents.perishable_decay import (
    prepare_warehouse_states_with_perishables,
    add_spoilage_cost_to_milp,
    DEFAULT_PERISHABLE_PARAMS,
    DecaySimulator,
)

DATA_DIR = "data/supply_chain"
N_DAYS = 100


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

    # Rich feature datasets built directly from supply_chain/.
    inv_raw = pd.read_csv("data/supply_chain/inventory.csv")
    demand_raw2 = pd.read_csv("data/supply_chain/demand.csv")
    warehouses_raw = pd.read_csv("data/supply_chain/warehouses.csv")
    products_raw = pd.read_csv("data/supply_chain/products.csv")
    suppliers_raw = pd.read_csv("data/supply_chain/suppliers.csv")
    proc_orders_raw = pd.read_csv("data/supply_chain/procurement_orders.csv")
    shipments_raw = pd.read_csv("data/supply_chain/shipments.csv")
    disruptions_raw = pd.read_csv("data/supply_chain/disruptions.csv")

    # Build inventory rich frame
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
    inv_rich["inventory_regime"] = inv_rich.apply(lambda r: 2 if r["on_hand"] < r["safety_stock"] * 0.5 else (1 if r["on_hand"] < r["safety_stock"] else 0), axis=1)
    inv_rich["date"] = pd.to_datetime(inv_rich["date"])
    inv_rich["day_of_week"] = inv_rich["date"].dt.dayofweek
    inv_rich["month"] = inv_rich["date"].dt.month
    inv_rich["is_weekend"] = (inv_rich["day_of_week"] >= 5).astype(int)
    inv_rich["storage_utilization"] = inv_rich["on_hand"] / inv_rich["warehouse_capacity"]
    inv_rich["days_of_supply"] = inv_rich["on_hand"] / (inv_rich["daily_demand"] + 1e-4)

    # Build procurement rich frame
    proc_raw = proc_orders_raw.merge(suppliers_raw, on="supplier_id", how="left", suffixes=("", "_sup"))
    proc_raw = proc_raw.merge(shipments_raw, on="order_id", how="left")
    # Map supplier IDs to canonical names expected by trained model
    supplier_id_map = {"S_Alpha": "Supplier_Alpha", "S_Beta": "Supplier_Beta",
                       "S_Delta": "Supplier_Delta", "S_Gamma": "Supplier_Gamma"}
    mapped_supplier = proc_raw["supplier_id"].map(lambda x: supplier_id_map.get(x, x))
    # sup_ one-hot columns
    sup_cols = {}
    for sid in ["Supplier_Alpha", "Supplier_Beta", "Supplier_Delta", "Supplier_Gamma"]:
        sup_cols[f"sup_{sid}"] = (mapped_supplier == sid).astype(int)

    proc_rich = pd.DataFrame({
        "date": pd.to_datetime(proc_raw["order_date"]).dt.strftime("%Y-%m-%d"),
        "day_of_week": pd.to_datetime(proc_raw["order_date"]).dt.dayofweek,
        "month": pd.to_datetime(proc_raw["order_date"]).dt.month,
        "is_weekend": (pd.to_datetime(proc_raw["order_date"]).dt.dayofweek >= 5).astype(int),
        "supplier_id": mapped_supplier,
        "warehouse_id": proc_raw["warehouse_id"],
        "sku_id": proc_raw["sku_id"],
        "order_qty": proc_raw["qty"],
        "order_quantity": proc_raw["qty"],
        "unit_cost": proc_raw["cost_mult"] * 10,
        "promised_lt": proc_raw["promised_lt"],
        "promised_lead_time": proc_raw["promised_lt"],
        "actual_lt": proc_raw["actual_lt"],
        "actual_lead_time": proc_raw["actual_lt"],
        "delay_days": proc_raw["actual_lt"] - proc_raw["promised_lt"],
        "is_delayed": (proc_raw["actual_lt"] > proc_raw["promised_lt"]).astype(int),
        "supplier_capacity": proc_raw["capacity"],
        "supplier_reliability": 1 - proc_raw["port_sens"],
        "supplier_reliability_prior": 1 - proc_raw["port_sens"],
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
        "fuel_price_index": 1.0,
    })
    for col, val in sup_cols.items():
        proc_rich[col] = val.values
    proc_rich["date"] = pd.to_datetime(proc_rich["date"])

    # Align dates to simulation timeline
    synth_dates = sorted(pd.to_datetime(demand["date"]).unique())
    for rich_df in (inv_rich, proc_rich):
        rich_df["date"] = pd.to_datetime(rich_df["date"])
    rich_inv_dates = sorted(inv_rich["date"].unique())
    rich_proc_dates = sorted(proc_rich["date"].unique())
    inv_date_map = dict(zip(rich_inv_dates, synth_dates[:len(rich_inv_dates)]))
    proc_date_map = dict(zip(rich_proc_dates, synth_dates[:len(rich_proc_dates)]))
    inv_rich["date"] = inv_rich["date"].map(inv_date_map)
    proc_rich["date"] = proc_rich["date"].map(proc_date_map)
    for rich_df in (inv_rich, proc_rich):
        rich_df["date"] = pd.to_datetime(rich_df["date"])
        rich_df["day_of_week"] = rich_df["date"].dt.dayofweek
        rich_df["month"] = rich_df["date"].dt.month
        rich_df["is_weekend"] = (rich_df["day_of_week"] >= 5).astype(int)

    # Pre-compute procurement features once
    proc_rich = _proc_create_features(proc_rich)
    proc_rich = proc_rich.loc[:, ~proc_rich.columns.duplicated()]

    return demand, inventory, proc, inv_rich, proc_rich, disruptions_raw, warehouses_raw, suppliers_raw


def _dow_sin_cos(rday):
    return math.sin(2 * math.pi * rday.dayofweek / 7.0), math.cos(2 * math.pi * rday.dayofweek / 7.0)


def run_simulation(mode="adaptive"):
    demand_df, inv_df, proc_df, inv_rich, proc_rich, disruptions_raw, warehouses_raw, suppliers_raw = load_env()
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

    inventory_agent._ensure_agent()
    opt = inventory_agent._agent.optimizer
    base_opt = opt.optimize_replenishment

    def prepared_optimize(warehouse_states):
        for w in warehouse_states:
            if "sku_id" not in w or w.get("sku_id") is None:
                w["sku_id"] = getattr(inventory_agent, "_current_sku", None)
        ws = prepare_warehouse_states_with_perishables(list(warehouse_states), DEFAULT_PERISHABLE_PARAMS)
        result = base_opt(ws)
        total_spoilage = 0.0
        spoilage_map = {}
        for w in warehouse_states:
            sku_id = w.get("sku_id")
            params = DEFAULT_PERISHABLE_PARAMS.get(sku_id) if sku_id else None
            if params and params.is_perishable:
                sim = DecaySimulator(params)
                _, sp = sim.simulate_decay(on_hand=float(w.get("current_inventory", 0)), daily_demand=float(w.get("daily_demand", 0)), days_ahead=opt.horizon_days)
                spoilage_map[w["warehouse_id"]] = params.disposal_cost_per_unit * sp
                total_spoilage += params.disposal_cost_per_unit * sp
            else:
                spoilage_map[w["warehouse_id"]] = 0.0
        result["total_spoilage_cost"] = round(total_spoilage, 2)
        result["total_cost_usd"] = round(result.get("total_cost_usd", 0.0) + total_spoilage, 2)
        for plan in result.get("warehouse_plans", []):
            wh_id = plan["warehouse_id"]
            sc = spoilage_map.get(wh_id, 0.0)
            plan["spoilage_cost"] = round(sc, 2)
            plan["total_wh_cost"] = round(plan.get("total_wh_cost", 0.0) + sc, 2)
        return result

    opt.optimize_replenishment = prepared_optimize



    dates = sorted(demand_df["date"].unique())[77:77 + N_DAYS]

    # Live state tracker: on_hand[(wh, sku)] and in_transit list of (arrival_day, wh, sku, qty)
    on_hand = {}
    in_transit = []  # list of dicts
    # Initialize from day 0 inv_rich
    init_day = pd.to_datetime(dates[0]) - pd.Timedelta(days=1)
    for wh in warehouses:
        for sku in skus:
            rows = inv_rich[(inv_rich["warehouse_id"] == wh) & (inv_rich["sku_id"] == sku)]
            if len(rows):
                first = rows.sort_values("date").iloc[0]
                on_hand[(wh, sku)] = float(first.get("on_hand", 100.0))
            else:
                on_hand[(wh, sku)] = 100.0

    # Demand lookup: daily demand per (date, sku, warehouse) -- approximate by total/num_warehouses
    demand_by_day_sku = demand_df.groupby(["date", "sku_id"], as_index=False).agg(qty=("quantity_sold", "sum"))

    metrics = {
        "service_level": [], "cost": [], "spoilage": [], "drift_count": 0,
        "retrain_events": [], "daily_rows": [],
    }

    os.makedirs("reports", exist_ok=True)

    for day in dates:
        rday = pd.to_datetime(day)
        # Process arrivals
        arriving = [o for o in in_transit if pd.to_datetime(o["arrival_day"]) <= rday]
        for o in arriving:
            on_hand[(o["wh"], o["sku"])] = on_hand.get((o["wh"], o["sku"]), 0.0) + o["qty"]
        in_transit = [o for o in in_transit if pd.to_datetime(o["arrival_day"]) > rday]

        for sku in skus:
            # Daily demand for this sku (total across retailers)
            dem_row = demand_by_day_sku[(demand_by_day_sku["sku_id"] == sku) & (pd.to_datetime(demand_by_day_sku["date"]) == rday)]
            total_demand = float(dem_row["qty"].sum()) if len(dem_row) else 0.0
            # Per-warehouse demand: split by warehouse capacity weights (simple: equal split)
            wh_demand = {wh: total_demand / len(warehouses) for wh in warehouses}

            # Spoilage from perishable decay
            spoiled_total = 0.0
            for wh in warehouses:
                params = DEFAULT_PERISHABLE_PARAMS.get(sku)
                if params and params.is_perishable:
                    sim = DecaySimulator(params)
                    _, sp = sim.simulate_decay(on_hand=on_hand[(wh, sku)], daily_demand=wh_demand[wh], days_ahead=1)
                    spoiled_total += sp
                    on_hand[(wh, sku)] = max(0.0, on_hand[(wh, sku)] - sp)

            # Demand features
            demand_subset = demand_df[(demand_df["sku_id"] == sku) & (pd.to_datetime(demand_df["date"]) <= rday)].tail(14)
            hist_qty = demand_subset["quantity_sold"] if len(demand_subset) else pd.Series([10.0])
            avg = float(hist_qty.mean()) if len(hist_qty) else 10.0
            dow_sin, dow_cos = _dow_sin_cos(rday)
            row_feat = {
                "lag_1": float(hist_qty.iloc[-1]) if len(hist_qty) else avg,
                "lag_7": float(hist_qty.iloc[-7]) if len(hist_qty) >= 7 else avg,
                "lag_14": float(hist_qty.iloc[0]) if len(hist_qty) >= 14 else avg,
                "roll_mean_7": float(hist_qty.tail(7).mean()) if len(hist_qty) else avg,
                "roll_std_7": float(hist_qty.tail(7).std()) if len(hist_qty) >= 2 else 1.0,
                "roll_mean_14": float(hist_qty.mean()) if len(hist_qty) else avg,
                "roll_std_14": float(hist_qty.std()) if len(hist_qty) >= 2 else 1.0,
                "dow_sin": dow_sin,
                "dow_cos": dow_cos,
                "regime_z": (float(hist_qty.iloc[-1]) - float(hist_qty.mean())) / (float(hist_qty.std()) + 1e-4) if len(hist_qty) >= 2 else 0.0,
            }
            feat_row = pd.Series(row_feat)
            features_df = pd.DataFrame([row_feat])

            # Inventory raw frame with LIVE on_hand injected
            inv_frame = inv_rich[(inv_rich["sku_id"] == sku) & (pd.to_datetime(inv_rich["date"]) <= rday)].copy()
            inv_frame = inv_frame[pd.to_datetime(inv_frame["date"]) >= rday - pd.Timedelta(days=90)].copy()
            inv_frame["date"] = pd.to_datetime(inv_frame["date"])
            for c in ("ending_inventory", "on_hand", "in_transit_inventory", "beginning_inventory"):
                if c in inv_frame.columns:
                    inv_frame[c] = inv_frame[c].astype(float)
            # Override ending_inventory/on_hand with live state per warehouse
            for wh in warehouses:
                mask = inv_frame["warehouse_id"] == wh
                if mask.any():
                    latest_idx = inv_frame[mask].index[-1]
                    inv_frame.loc[latest_idx, "ending_inventory"] = float(on_hand.get((wh, sku), 0.0))
                    inv_frame.loc[latest_idx, "on_hand"] = float(on_hand.get((wh, sku), 0.0))
                    inv_frame.loc[latest_idx, "in_transit_inventory"] = float(sum(o["qty"] for o in in_transit if o["wh"] == wh and o["sku"] == sku))

            # Procurement frame (pre-computed features, sliced by date)
            proc_frame = proc_rich[pd.to_datetime(proc_rich["date"]) <= rday].copy()
            proc_frame = proc_frame[pd.to_datetime(proc_frame["date"]) >= rday - pd.Timedelta(days=90)].copy()
            proc_frame["date"] = pd.to_datetime(proc_frame["date"])

            inventory_agent._current_sku = sku

            # Honest state before demand
            on_hand_before = {wh: on_hand[(wh, sku)] for wh in warehouses}

            sim_state = {
                "date": str(rday.date()),
                "sku_id": sku,
                "warehouse_id": None,
                "feature_row": feat_row,
                "features": inv_frame,
                "feature_df": proc_frame,
                "inventory_df": inv_frame,
            }

            # Demand runs first via coordinator intra-cycle enrichment

            if mode == "baseline":
                # Naive baseline: 7-day MA forecast, no regime, no P10/P90, no perishable adjustment
                naive_p50 = avg
                decision = {
                    "regime": "Normal",
                    "demand": {"P10": naive_p50, "P50": naive_p50, "P90": naive_p50},
                    "inventory": {"reorder_qty": max(0.0, naive_p50 * 7 - sum(on_hand[(wh, sku)] for wh in warehouses))},
                    "procurement": {"allocations": [{"supplier_id": "Supplier_Alpha", "allocated_qty": max(0.0, naive_p50 * 7 - sum(on_hand[(wh, sku)] for wh in warehouses)), "quantity": max(0.0, naive_p50 * 7 - sum(on_hand[(wh, sku)] for wh in warehouses))}]},
                    "conflict_resolved": False,
                }
                # Naive single-supplier ordering, no MILP
                reorder_qty = decision["inventory"]["reorder_qty"]
                proc_allocs = decision["procurement"]["allocations"]
                spoilage_val = 0.0
                total_cost = reorder_qty * 10.0
                drift_detected = False
                retrain_triggered = False
            else:
                decision = coord.run_cycle(sim_state)
            if day == dates[5] and sku == skus[0]:
                inv_frame.to_csv("debug_inv_frame.csv", index=False)
                print("  saved inv_frame", inv_frame.shape)
                print("  analysis_error:", repr(inventory_agent.analysis_error))
                print("  use_stub:", inventory_agent.use_stub)
                la = inventory_agent.last_analysis or {}
                print("SIM DEBUG day5 plans:", la.get("milp_optimal_plan", {}).get("warehouse_plans"))
                print("SIM DEBUG total_reorder:", la.get("milp_optimal_plan", {}).get("total_reorder_qty"))
                print("  PLANS:", (inventory_agent.last_analysis or {}).get("milp_optimal_plan", {}).get("warehouse_plans"))
                print("  inv_frame rday wh counts:", inv_frame[pd.to_datetime(inv_frame["date"])==rday]["warehouse_id"].value_counts().to_dict())
                # check engineered
                eng = inventory_agent._create_features(inv_frame.copy()) if inventory_agent._create_features else None
                if eng is not None:
                    print("  engineered rday wh counts:", eng[pd.to_datetime(eng["date"])==rday]["warehouse_id"].value_counts().to_dict() if "warehouse_id" in eng.columns else "no wh col")
                print("  agent _warehouse_id:", repr(inventory_agent._warehouse_id))

            # Compute honest fulfillment/stockout
            fulfilled_total = 0.0
            stockout_total = 0.0
            for wh in warehouses:
                d = wh_demand[wh]
                avail = on_hand_before[wh]
                fulfilled = min(avail, d)
                stockout = max(0.0, d - avail)
                fulfilled_total += fulfilled
                stockout_total += stockout
                # Deduct fulfilled demand from on_hand
                on_hand[(wh, sku)] = max(0.0, on_hand[(wh, sku)] - fulfilled)

            total_demand = sum(wh_demand[wh] for wh in warehouses)
            svc = (fulfilled_total / total_demand * 100.0) if total_demand > 0 else 100.0

            inv_raw = inventory_agent.last_analysis or {}
            milp_plan = inv_raw.get("milp_optimal_plan", {}) if isinstance(inv_raw, dict) else {}
            spoilage_val = milp_plan.get("total_spoilage_cost", 0.0)
            total_cost = milp_plan.get("total_cost_usd", 0.0)
            reorder_qty = decision.get("inventory", {}).get("reorder_qty", 0.0) or 0.0

            # Procurement allocations -> schedule in-transit
            proc_allocs = decision.get("procurement", {}).get("allocations", []) or []
            proc_allocated_qty = 0.0
            for alloc in proc_allocs:
                if isinstance(alloc, dict):
                    q = float(alloc.get("allocated_qty", alloc.get("quantity", alloc.get("qty", 0))) or 0)
                    proc_allocated_qty += q
                    # lead time from suppliers
                    lt = 3
                    for s in suppliers_raw.itertuples():
                        if str(s.supplier_id) == str(alloc.get("supplier_id")):
                            lt = int(s.promised_lt)
                            break
                    # disruptions may extend lead time
                    for _, dr in disruptions_raw.iterrows():
                        if pd.to_datetime(dr["start_date"]) <= rday <= pd.to_datetime(dr["end_date"]):
                            if str(dr["affected_entity"]) in (str(alloc.get("supplier_id")), "ALL"):
                                lt = int(lt * (1 + dr["severity"]))
                    arrival = rday + pd.Timedelta(days=lt)
                    wh = alloc.get("warehouse_id", warehouses[0])
                    in_transit.append({"arrival_day": str(arrival.date()), "wh": wh, "sku": sku, "qty": q})

            drift_detected = False
            retrain_triggered = False
            try:
                risk_cards = inv_raw.get("warehouse_risk_predictions", []) if isinstance(inv_raw, dict) else []
                for wh in warehouses:
                    actual_ss_row = inv_df[(inv_df["warehouse_id"] == wh) & (inv_df["sku_id"] == sku) & (pd.to_datetime(inv_df["date"]) == rday)]
                    actual_ss = float(actual_ss_row.iloc[0].get("safety_stock", 100.0)) if len(actual_ss_row) else 100.0
                    card = next((c for c in risk_cards if str(c.get("warehouse_id")) == str(wh)), risk_cards[0] if risk_cards else {})
                    pred_p50 = float(card.get("predicted_ss_p50", 0.0)) if isinstance(card, dict) else 0.0
                    drift = inventory_agent._agent.check_concept_drift(actual_ss, pred_p50, warehouse_id=wh, sku_id=sku)
                    if drift.get("drift_detected"):
                        drift_detected = True
                        metrics["drift_count"] += 1
                        full_inv_frame = inv_rich[pd.to_datetime(inv_rich["date"]) <= rday].copy()
                        full_inv_frame["date"] = pd.to_datetime(full_inv_frame["date"])
                        retrain = inventory_agent.maybe_auto_retrain(drift, {"date": str(rday.date()), "sku_id": sku}, full_inv_frame)
                        if retrain and retrain.get("retrain_triggered"):
                            retrain_triggered = True
                            metrics["retrain_events"].append(retrain)
                # record sample
                raw_rows = inv_rich[(inv_rich["sku_id"] == sku) & (pd.to_datetime(inv_rich["date"]) == rday)]
                if len(raw_rows) > 0:
                    raw_row = raw_rows.iloc[0].to_dict()
                    raw_row["date"] = str(raw_row["date"])[:10]
                    inventory_agent.record_sample_for_retrain(raw_row)
            except Exception as e:
                pass


            metrics["cost"].append(float(total_cost or 0.0))
            metrics["spoilage"].append(float(spoilage_val or 0.0))
            metrics["service_level"].append(float(svc))
            metrics["daily_rows"].append({
                "date": str(rday.date()),
                "sku_id": sku,
                "actual_demand": total_demand,
                "forecast_p10": decision.get("demand", {}).get("P10", 0.0),
                "forecast_p50": decision.get("demand", {}).get("P50", 0.0),
                "forecast_p90": decision.get("demand", {}).get("P90", 0.0),
                "regime": decision.get("regime", "Normal"),
                "total_on_hand": sum(on_hand[(wh, sku)] for wh in warehouses),
                "reorder_qty": reorder_qty,
                "proc_allocated_qty": proc_allocated_qty,
                "stockout_qty": stockout_total,
                "service_level_pct": svc,
                "total_cost_usd": float(total_cost or 0.0),
                "spoilage_cost_usd": float(spoilage_val or 0.0),
                "conflict_resolved": decision.get("conflict_resolved", False),
                "drift_detected": drift_detected,
                "retrain_triggered": retrain_triggered,
            })

            print(f"{day} {sku}: regime={decision.get('regime')} P50={decision.get('demand', {}).get('P50')} reorder={reorder_qty} proc_allocs={proc_allocs} conflict={decision.get('conflict_resolved')} spoilage={spoilage_val} svc={svc:.1f}%")

    # Save daily metrics
    daily_df = pd.DataFrame(metrics["daily_rows"])
    daily_df.to_csv("reports/simulation_daily_metrics.csv", index=False)

    print("\n=== Summary ===")
    print(f"Days: {len(dates)} SKUs: {len(skus)} Warehouses: {len(warehouses)}")
    print(f"Avg service level: {np.mean(metrics['service_level']) if metrics['service_level'] else 0:.2f}")
    print(f"Avg cost: {np.mean(metrics['cost']) if metrics['cost'] else 0:.2f}")
    print(f"Avg spoilage: {np.mean(metrics['spoilage']) if metrics['spoilage'] else 0:.2f}")
    print(f"Drift alerts: {metrics['drift_count']}")
    print(f"Retrain events: {len(metrics['retrain_events'])}")
    print(f"Total stockouts: {sum(r['stockout_qty'] for r in metrics['daily_rows']):.0f}")
    print(f"Non-zero reorders: {sum(1 for r in metrics['daily_rows'] if r['reorder_qty'] > 0)}")
    print(f"Non-empty proc allocs: {sum(1 for r in metrics['daily_rows'] if r['proc_allocated_qty'] > 0)}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["adaptive", "baseline", "both"], default="both")
    args = parser.parse_args()

    os.makedirs("reports", exist_ok=True)

    if args.mode in ("adaptive", "both"):
        run_simulation(mode="adaptive")
        # Save adaptive metrics (already saved by run_simulation)
        adaptive_df = pd.read_csv("reports/simulation_daily_metrics.csv")
        adaptive_row = {
            "mode": "adaptive",
            "total_cost": adaptive_df["total_cost_usd"].sum(),
            "avg_service_level_pct": adaptive_df["service_level_pct"].mean(),
            "total_stockout_units": adaptive_df["stockout_qty"].sum(),
            "total_spoilage_cost": adaptive_df["spoilage_cost_usd"].sum(),
            "drift_events": int(adaptive_df["drift_detected"].sum()),
            "retrain_events": int(adaptive_df["retrain_triggered"].sum()),
            "nonzero_reorders": int((adaptive_df["reorder_qty"] > 0).sum()),
        }

    if args.mode in ("baseline", "both"):
        # Save adaptive metrics first if running both
        if args.mode == "both":
            import shutil
            shutil.copy("reports/simulation_daily_metrics.csv", "reports/simulation_daily_metrics_adaptive.csv")
        run_simulation(mode="baseline")
        baseline_df = pd.read_csv("reports/simulation_daily_metrics.csv")
        baseline_row = {
            "mode": "baseline",
            "total_cost": baseline_df["total_cost_usd"].sum(),
            "avg_service_level_pct": baseline_df["service_level_pct"].mean(),
            "total_stockout_units": baseline_df["stockout_qty"].sum(),
            "total_spoilage_cost": baseline_df["spoilage_cost_usd"].sum(),
            "drift_events": 0,
            "retrain_events": 0,
            "nonzero_reorders": int((baseline_df["reorder_qty"] > 0).sum()),
        }

    if args.mode == "both":
        # Restore adaptive metrics
        import shutil
        shutil.copy("reports/simulation_daily_metrics_adaptive.csv", "reports/simulation_daily_metrics.csv")
        summary = pd.DataFrame([baseline_row, adaptive_row])
        summary.to_csv("reports/baseline_vs_adaptive_summary.csv", index=False)
        print("\n=== Baseline vs Adaptive Summary ===")
        print(summary.to_string(index=False))
    elif args.mode == "adaptive":
        print("Adaptive run complete.")
    else:
        print("Baseline run complete.")
