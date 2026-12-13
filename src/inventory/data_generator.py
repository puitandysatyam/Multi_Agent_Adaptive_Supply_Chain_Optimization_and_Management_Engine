"""
Synthetic Multi-Warehouse Inventory & Stockout Risk Dataset Generator
for Adaptive Multi-Agent Supply Chain Optimization.

Generates realistic daily inventory, demand fulfillment, holding cost, and stockout
time-series data aligned with Demand & Procurement Agents (SKU_01, SKU_02, SKU_03)
across 3 Regional Warehouses:
- WH_Central (High capacity, lowest holding cost, hub for transshipment)
- WH_North   (Medium capacity, moderate holding cost, higher demand volatility)
- WH_South   (Compact capacity, higher holding cost, sensitive to supply shocks)

Targets:
- target_safety_stock: Optimal risk-adjusted safety stock units (Regression / Quantile P10, P50, P90)
- is_stockout_risk: Binary indicator (1 if Days of Supply < lead_time_days or ending_inventory < safety buffer)
- inventory_regime: 3-class regime (0: Healthy, 1: Low Stock / Reorder Alert, 2: Critical Stockout Risk)
"""

import os
from datetime import datetime, timedelta
import numpy as np
import pandas as pd


WAREHOUSE_CONFIGS = {
    "WH_Central": {
        "capacity_mult": 1.40,
        "demand_mult": 1.25,
        "holding_cost_mult": 0.90,
        "stockout_penalty_mult": 1.00,
        "ordering_cost": 110.0,
        "base_lead_time": 4.5,
        "volatility_mult": 0.95,
    },
    "WH_North": {
        "capacity_mult": 1.00,
        "demand_mult": 0.95,
        "holding_cost_mult": 1.05,
        "stockout_penalty_mult": 1.15,
        "ordering_cost": 125.0,
        "base_lead_time": 5.5,
        "volatility_mult": 1.15,
    },
    "WH_South": {
        "capacity_mult": 0.85,
        "demand_mult": 0.85,
        "holding_cost_mult": 1.18,
        "stockout_penalty_mult": 1.25,
        "ordering_cost": 135.0,
        "base_lead_time": 6.0,
        "volatility_mult": 1.25,
    },
}

SKU_CONFIGS = {
    "SKU_01": {"base_demand": 120.0, "base_capacity": 1800, "base_holding": 0.35, "base_stockout": 9.5},
    "SKU_02": {"base_demand": 70.0, "base_capacity": 1100, "base_holding": 0.65, "base_stockout": 18.0},
    "SKU_03": {"base_demand": 35.0, "base_capacity": 600, "base_holding": 1.40, "base_stockout": 42.0},
}


def generate_inventory_dataset(
    start_date: str = "2024-01-01",
    num_days: int = 730,
    seed: int = 42,
) -> pd.DataFrame:
    if num_days < 1:
        raise ValueError("num_days must be >= 1.")

    rng = np.random.default_rng(seed)
    start_dt = datetime.strptime(start_date, "%Y-%m-%d")
    date_range = [start_dt + timedelta(days=i) for i in range(num_days)]

    # Macro exogenous signals (shared across network)
    demand_volatility = np.zeros(num_days)
    supply_disruption = np.zeros(num_days)

    for i in range(num_days):
        prev_v = demand_volatility[i - 1] if i > 0 else 0.25
        v_season = 0.28 + 0.16 * np.sin(2 * np.pi * i / 365.0)
        demand_volatility[i] = np.clip(
            0.72 * prev_v + 0.28 * v_season + rng.normal(0.0, 0.05),
            0.05,
            0.98,
        )

    # Controlled stress windows (demand surges + supply delays in both train and last-90-day test set)
    stress_windows = [
        (75, 92, 0.45),     # Q1 Yr1 demand surge
        (220, 238, 0.42),   # Mid-year replenishment delay
        (395, 415, 0.50),   # Yr2 peak season crunch
        (540, 558, 0.38),   # Regional stockout wave
        (660, 678, 0.48),   # Test-set severe demand + supply shock
        (702, 715, 0.35),   # Test-set moderate volatility spike
    ]
    for start_w, end_w, mag in stress_windows:
        for d in range(start_w, min(end_w, num_days)):
            mid = 0.5 * (start_w + end_w)
            width = max(1.0, (end_w - start_w) / 2.5)
            val = mag * np.exp(-0.5 * ((d - mid) / width) ** 2)
            supply_disruption[d] = max(supply_disruption[d], val)
            demand_volatility[d] = np.clip(demand_volatility[d] + 0.65 * val, 0.05, 0.99)

    records = []
    for wh_id, w_cfg in WAREHOUSE_CONFIGS.items():
        for sku_id, k_cfg in SKU_CONFIGS.items():
            wh_cap = int(round(k_cfg["base_capacity"] * w_cfg["capacity_mult"]))
            base_dem = k_cfg["base_demand"] * w_cfg["demand_mult"]
            unit_hold = round(k_cfg["base_holding"] * w_cfg["holding_cost_mult"], 3)
            stockout_pen = round(k_cfg["base_stockout"] * w_cfg["stockout_penalty_mult"], 2)

            # Initialize inventory at ~60% of warehouse capacity
            curr_inv = 0.60 * wh_cap
            pipeline_orders = []  # list of (arrival_day_idx, qty)

            for i, dt in enumerate(date_range):
                dow = dt.weekday()
                month = dt.month
                is_weekend = 1 if dow >= 5 else 0

                # Receive due replenishments
                incoming = 0.0
                remaining_pipeline = []
                for arr_day, qty in pipeline_orders:
                    if arr_day <= i:
                        incoming += qty
                    else:
                        remaining_pipeline.append((arr_day, qty))
                pipeline_orders = remaining_pipeline

                beg_inv = min(float(wh_cap), curr_inv + incoming)

                # Daily demand with seasonality, weekend effect, and stress surge
                season_mult = 1.0 + 0.18 * np.sin(2 * np.pi * i / 365.0)
                weekend_mult = 1.12 if is_weekend else 0.96
                shock_mult = 1.0 + 0.55 * supply_disruption[i]
                daily_dem = max(
                    5.0,
                    base_dem * season_mult * weekend_mult * shock_mult
                    * rng.normal(1.0, 0.12 * w_cfg["volatility_mult"]),
                )

                # Dynamic lead time affected by supply disruption
                eff_lt = max(
                    1.5,
                    w_cfg["base_lead_time"] + 5.5 * supply_disruption[i] + rng.normal(0.0, 0.45),
                )

                # Fulfill demand
                end_inv = max(0.0, beg_inv - daily_dem)
                storage_util = end_inv / wh_cap

                # Base-stock replenishment trigger accounting for in-transit pipeline inventory
                in_transit_qty = sum(q for _, q in pipeline_orders)
                inv_position = end_inv + in_transit_qty
                reorder_point = base_dem * (w_cfg["base_lead_time"] + 1.8)
                if inv_position < reorder_point:
                    order_qty = min(max(0.0, wh_cap - inv_position), base_dem * 6.5)
                    if order_qty > 0.0:
                        arr_idx = i + int(round(eff_lt))
                        pipeline_orders.append((arr_idx, order_qty))
                        in_transit_qty = sum(q for _, q in pipeline_orders)

                # Ground-truth optimal risk-adjusted safety stock (z * sigma_d * sqrt(LT) + disruption buffer)
                # Using z = 1.65 (95% CSL) + dynamic disruption risk buffer
                sigma_d = base_dem * (0.14 + 0.22 * demand_volatility[i]) * w_cfg["volatility_mult"]
                base_ss = 1.65 * sigma_d * np.sqrt(eff_lt)
                disruption_buffer = base_dem * 1.45 * supply_disruption[i]
                target_ss = max(
                    10.0,
                    base_ss + disruption_buffer + rng.normal(0.0, 0.04 * base_dem),
                )

                # Days of supply & regime labels
                dos = end_inv / max(daily_dem, 1.0)
                if dos >= eff_lt * 0.95 and end_inv >= target_ss * 1.15:
                    inv_regime = 0  # Healthy
                elif dos >= eff_lt * 0.50 and end_inv >= target_ss * 0.55:
                    inv_regime = 1  # Low Stock / Reorder Alert
                else:
                    inv_regime = 2  # Critical Stockout Risk

                is_stockout_risk = 1 if inv_regime >= 1 else 0

                records.append(
                    {
                        "date": dt.strftime("%Y-%m-%d"),
                        "day_of_week": dow,
                        "month": month,
                        "is_weekend": is_weekend,
                        "warehouse_id": wh_id,
                        "sku_id": sku_id,
                        "beginning_inventory": round(float(beg_inv), 2),
                        "incoming_replenishment": round(float(incoming), 2),
                        "daily_demand": round(float(daily_dem), 2),
                        "ending_inventory": round(float(end_inv), 2),
                        "in_transit_inventory": round(float(in_transit_qty), 2),
                        "warehouse_capacity": wh_cap,
                        "storage_utilization": round(float(storage_util), 4),
                        "unit_holding_cost": unit_hold,
                        "stockout_penalty_cost": stockout_pen,
                        "ordering_cost": w_cfg["ordering_cost"],
                        "lead_time_days": round(float(eff_lt), 3),
                        "demand_volatility_index": round(float(demand_volatility[i]), 4),
                        "supply_disruption_signal": round(float(supply_disruption[i]), 4),
                        "days_of_supply": round(float(dos), 3),
                        "target_safety_stock": round(float(target_ss), 2),
                        "is_stockout_risk": is_stockout_risk,
                        "inventory_regime": inv_regime,
                    }
                )
                curr_inv = end_inv

    return pd.DataFrame(records)


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    df = generate_inventory_dataset()
    out_path = "data/inventory_dataset.csv"
    df.to_csv(out_path, index=False)
    print(f"Generated {len(df)} inventory records -> {out_path}")
    print("Inventory regime distribution:\n", df["inventory_regime"].value_counts().sort_index())
    print("Binary stockout risk rate:", round(df["is_stockout_risk"].mean(), 4))
