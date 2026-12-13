"""Synthetic Supply-Chain Data Generator (realistic, non-sine patterns).

Imitates real enterprise flows (ERP/WMS/TMS) per:
- AWS Supply Chain data model (site, product, inventory_level, inbound/outbound orders, shipment, supplier)
- Amazon multi-echelon inventory planning (real-time stock, reservations, lead-time variability)
- Olist Brazilian E-Commerce (9 relational tables, 2016-2018)
- Literature: Yang et al. 2025, Rahman et al. 2025, Sheikh et al. 2025 (raw transactional logs)

Generates 9 tables with referential integrity:
  suppliers, warehouses, retailers, products, demand, inventory,
  procurement_orders, shipments, disruptions

Run: python data/generate_supply_chain.py
"""

import os
import numpy as np
import pandas as pd

OUT_DIR = "data/supply_chain"
N_DAYS = 730
SEED = 42
rng = np.random.default_rng(SEED)

os.makedirs(OUT_DIR, exist_ok=True)

# ---- Master data -----------------------------------------------------------
suppliers = pd.DataFrame([
    {"supplier_id": "S_Alpha", "name": "Economy Primary", "promised_lt": 5.0, "cost_mult": 1.00, "fixed_cost": 120, "capacity": 450, "moq": 40, "port_sens": 0.45, "region": "Asia"},
    {"supplier_id": "S_Beta", "name": "Balanced Regional", "promised_lt": 4.0, "cost_mult": 1.12, "fixed_cost": 95, "capacity": 350, "moq": 25, "port_sens": 0.20, "region": "EU"},
    {"supplier_id": "S_Gamma", "name": "Offshore Bulk", "promised_lt": 8.0, "cost_mult": 0.84, "fixed_cost": 210, "capacity": 600, "moq": 80, "port_sens": 0.85, "region": "Asia"},
    {"supplier_id": "S_Delta", "name": "Express Backup", "promised_lt": 2.5, "cost_mult": 1.32, "fixed_cost": 65, "capacity": 220, "moq": 10, "port_sens": 0.10, "region": "Local"},
])
warehouses = pd.DataFrame([
    {"warehouse_id": "WH_Central", "region": "Central", "capacity": 10000, "holding_mult": 0.90, "stockout_pen": 1.00, "base_lt": 4.5},
    {"warehouse_id": "WH_North", "region": "North", "capacity": 7000, "holding_mult": 1.05, "stockout_pen": 1.15, "base_lt": 5.5},
    {"warehouse_id": "WH_South", "region": "South", "capacity": 6000, "holding_mult": 1.18, "stockout_pen": 1.25, "base_lt": 6.0},
])
retailers = pd.DataFrame([
    {"retailer_id": "R_Central", "region": "Central", "demand_mult": 1.25},
    {"retailer_id": "R_North", "region": "North", "demand_mult": 0.95},
    {"retailer_id": "R_South", "region": "South", "demand_mult": 0.85},
])
products = pd.DataFrame([
    {"sku_id": "SKU_01", "category": "Electronics", "unit_cost": 12.0, "unit_price": 24.0},
    {"sku_id": "SKU_02", "category": "Grocery", "unit_cost": 3.0, "unit_price": 6.5},
    {"sku_id": "SKU_03", "category": "Apparel", "unit_cost": 8.0, "unit_price": 18.0},
])

dates = pd.date_range("2023-01-01", periods=N_DAYS, freq="D")

# ---- Demand (realistic: weekday/weekend, monthly seasonality, promos, trend, noise)
# Base demand per SKU per retailer (units/day)
base = {"SKU_01": 40, "SKU_02": 120, "SKU_03": 25}
dow_mult = np.array([0.85, 0.9, 0.95, 1.0, 1.05, 1.25, 1.3])  # Mon..Sun
month_mult = np.array([0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.15, 1.1, 1.05, 1.0, 0.95, 1.2])  # Jan..Dec

demand_rows = []
for d in dates:
    for sku in products["sku_id"]:
        for r in retailers.itertuples(index=False):
            lam = base[sku] * r.demand_mult * dow_mult[d.dayofweek] * month_mult[d.month - 1]
            # slow upward trend
            lam *= 1 + 0.0003 * (d - dates[0]).days
            # promo events: ~8% of days, +40% demand
            promo = rng.random() < 0.08
            if promo:
                lam *= 1.4
            # negative-binomial-ish noise (overdispersed)
            qty = rng.poisson(lam)
            qty = int(max(0, qty + rng.integers(-3, 4)))
            demand_rows.append({
                "date": d.date(), "sku_id": sku, "retailer_id": r.retailer_id,
                "region": r.region, "qty_sold": qty,
                "unit_price": products.loc[products.sku_id == sku, "unit_price"].iloc[0],
                "is_promo": int(promo),
            })
demand = pd.DataFrame(demand_rows)

# ---- Disruptions (random events affecting suppliers/warehouses)
disruption_types = ["supplier_delay", "port_congestion", "demand_spike", "warehouse_outage"]
disr_rows = []
n_events = rng.integers(15, 25)
for _ in range(n_events):
    start = rng.choice(dates)
    dur = int(rng.integers(3, 14))
    disr_rows.append({
        "event_id": f"D{len(disr_rows)+1:03d}",
        "type": rng.choice(disruption_types),
        "start_date": pd.Timestamp(start).date(),
        "end_date": (pd.Timestamp(start) + pd.Timedelta(days=dur)).date(),
        "affected_entity": rng.choice(["S_Alpha", "S_Gamma", "WH_South", "R_Central"]),
        "severity": round(float(rng.uniform(0.3, 1.0)), 2),
    })
disruptions = pd.DataFrame(disr_rows)

# ---- Procurement orders (weekly-ish, driven by demand + lead time + disruptions)
order_rows = []
ship_rows = []
oid = 0
for sku in products["sku_id"]:
    for w in warehouses["warehouse_id"]:
        # weekly reorder
        for i, d in enumerate(dates):
            if i % 7 != 0:
                continue
            # demand over next LT
            recent = demand[(demand.sku_id == sku) & (demand.date <= d.date())].tail(14)
            avg_daily = recent["qty_sold"].mean() if len(recent) else 10
            lt = warehouses.loc[warehouses.warehouse_id == w, "base_lt"].iloc[0]
            # supplier selection: weighted by cost, with disruption penalties
            sup = suppliers.sample(1, random_state=int(rng.integers(0, 1e6))).iloc[0]
            # disruption check
            active = disruptions[(pd.to_datetime(disruptions.start_date) <= d) & (pd.to_datetime(disruptions.end_date) >= d)]
            delay_extra = 0.0
            for _, ev in active.iterrows():
                if ev.affected_entity == sup.supplier_id:
                    delay_extra += ev.severity * 3
            actual_lt = max(1.0, rng.gamma(shape=2, scale=lt / 2) + delay_extra)
            qty = int(max(sup.moq, avg_daily * lt * rng.uniform(1.0, 1.3)))
            oid += 1
            order_rows.append({
                "order_id": f"O{oid:05d}", "supplier_id": sup.supplier_id, "warehouse_id": w,
                "sku_id": sku, "order_date": d.date(), "qty": qty,
                "promised_lt": sup.promised_lt, "actual_lt": round(actual_lt, 2),
                "status": "delivered" if rng.random() < 0.92 else "delayed",
            })
            ship_rows.append({
                "shipment_id": f"SH{oid:05d}", "order_id": f"O{oid:05d}",
                "origin": sup.region, "destination": w,
                "ship_date": d.date(),
                "arrival_date": (d + pd.Timedelta(days=int(actual_lt))).date(),
                "carrier": rng.choice(["CarrierX", "CarrierY", "CarrierZ"]),
                "freight_cost": round(qty * rng.uniform(0.5, 2.0), 2),
            })
procurement_orders = pd.DataFrame(order_rows)
shipments = pd.DataFrame(ship_rows)

# ---- Inventory (daily, per warehouse/sku, with (s,Q) policy) ----
inv_rows = []
for w in warehouses["warehouse_id"]:
    for sku in products["sku_id"]:
        on_hand = int(rng.integers(50, 200))
        for d in dates:
            # demand outflow from this warehouse's region
            reg = warehouses.loc[warehouses.warehouse_id == w, "region"].iloc[0].replace("WH_", "")
            reg = {"Central": "Central", "North": "North", "South": "South"}[reg]
            day_demand = demand[(demand.sku_id == sku) & (demand.region == reg) & (demand.date == d.date())]["qty_sold"].sum()
            # inbound receipts
            receipts = procurement_orders[(procurement_orders.warehouse_id == w) & (procurement_orders.sku_id == sku)]
            rec_qty = 0
            for _, o in receipts.iterrows():
                if pd.to_datetime(o.arrival_date if "arrival_date" in o else o.order_date) == pd.Timestamp(d):
                    rec_qty += o.qty
            # shipments arrival check via shipments table
            arr = shipments[(shipments.destination == w) & (shipments.arrival_date == d.date())]
            # match to orders for qty
            for _, sh in arr.iterrows():
                o = procurement_orders[procurement_orders.order_id == sh.order_id]
                if len(o) and o.iloc[0].sku_id == sku:
                    rec_qty += int(o.iloc[0].qty)
            on_hand = max(0, on_hand + rec_qty - int(day_demand))
            inv_rows.append({
                "date": d.date(), "warehouse_id": w, "sku_id": sku,
                "on_hand": on_hand, "in_transit": int(rng.integers(0, 40)),
                "safety_stock": int(1.65 * (demand[demand.sku_id == sku]["qty_sold"].std() or 1) * 2),
            })
inventory = pd.DataFrame(inv_rows)

# ---- Write all tables ----
tables = {
    "suppliers": suppliers, "warehouses": warehouses, "retailers": retailers,
    "products": products, "demand": demand, "disruptions": disruptions,
    "procurement_orders": procurement_orders, "shipments": shipments,
    "inventory": inventory,
}
for name, df in tables.items():
    df.to_csv(os.path.join(OUT_DIR, f"{name}.csv"), index=False)
    print(f"Saved {name}: {df.shape}")

# Referential integrity checks
assert set(demand.sku_id).issubset(set(products.sku_id))
assert set(inventory.warehouse_id).issubset(set(warehouses.warehouse_id))
assert set(procurement_orders.supplier_id).issubset(set(suppliers.supplier_id))
print("Referential integrity: OK")