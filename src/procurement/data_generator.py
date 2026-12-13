"""
Synthetic Procurement & Supplier Delay Dataset Generator
for Adaptive Multi-Agent Supply Chain Optimization.

Generates realistic daily procurement & supplier performance time-series data
aligned with the Demand Agent's SKUs (SKU_01, SKU_02, SKU_03) across 4 Suppliers:
- Supplier_Alpha (Economy Primary: low cost, high capacity, moderate risk)
- Supplier_Beta  (Balanced Regional: medium cost, fast, high reliability)
- Supplier_Gamma (Offshore Bulk: lowest unit cost, high MOQ, high port/weather delay risk)
- Supplier_Delta (Express Backup: premium cost, ultra-fast, low MOQ, disruption resilient)

Targets:
- actual_lead_time: Realized delivery lead time in days (Regression / Quantile P10, P50, P90)
- delay_days: max(0, actual_lead_time - promised_lead_time)
- is_delayed: Binary indicator (1 if delay_days >= 1.5 days)
- delay_regime: 3-class regime (0: On-Time, 1: Moderate Delay, 2: Severe Disruption)
"""

import os
import numpy as np
import pandas as pd
from datetime import datetime, timedelta


def generate_procurement_dataset(
    start_date: str = "2024-01-01",
    num_days: int = 730,
    seed: int = 42,
) -> pd.DataFrame:
    np.random.seed(seed)
    start_dt = datetime.strptime(start_date, "%Y-%m-%d")
    date_range = [start_dt + timedelta(days=i) for i in range(num_days)]

    suppliers = {
        "Supplier_Alpha": {
            "promised_lt": 5.0,
            "base_unit_cost_mult": 1.00,
            "fixed_order_cost": 120.0,
            "capacity": 450,
            "moq": 40,
            "base_reliability": 0.90,
            "port_sensitivity": 0.45,
            "weather_sensitivity": 0.35,
            "capacity_util_base": 0.72,
            "noise_std": 0.65,
        },
        "Supplier_Beta": {
            "promised_lt": 4.0,
            "base_unit_cost_mult": 1.12,
            "fixed_order_cost": 95.0,
            "capacity": 350,
            "moq": 25,
            "base_reliability": 0.95,
            "port_sensitivity": 0.20,
            "weather_sensitivity": 0.25,
            "capacity_util_base": 0.68,
            "noise_std": 0.45,
        },
        "Supplier_Gamma": {
            "promised_lt": 8.0,
            "base_unit_cost_mult": 0.84,
            "fixed_order_cost": 210.0,
            "capacity": 600,
            "moq": 80,
            "base_reliability": 0.80,
            "port_sensitivity": 0.85,
            "weather_sensitivity": 0.60,
            "capacity_util_base": 0.78,
            "noise_std": 1.05,
        },
        "Supplier_Delta": {
            "promised_lt": 2.5,
            "base_unit_cost_mult": 1.32,
            "fixed_order_cost": 65.0,
            "capacity": 220,
            "moq": 10,
            "base_reliability": 0.98,
            "port_sensitivity": 0.10,
            "weather_sensitivity": 0.15,
            "capacity_util_base": 0.55,
            "noise_std": 0.30,
        },
    }

    sku_configs = {
        "SKU_01": {"base_cost": 14.0, "base_order_qty": 160.0, "handling_complexity": 1.0},
        "SKU_02": {"base_cost": 34.0, "base_order_qty": 90.0, "handling_complexity": 1.15},
        "SKU_03": {"base_cost": 98.0, "base_order_qty": 45.0, "handling_complexity": 1.30},
    }

    # Macro exogenous supply-side signals (shared across network)
    t = np.arange(num_days)
    # Port congestion index (0 to 1) with seasonal peaks & AR(1) persistence
    port_congestion = np.zeros(num_days)
    weather_risk = np.zeros(num_days)
    fuel_price_index = 1.0 + 0.15 * np.sin(2 * np.pi * t / 365.0) + np.cumsum(np.random.normal(0, 0.004, num_days))
    fuel_price_index = np.clip(fuel_price_index, 0.75, 1.55)

    for i in range(num_days):
        season = 0.25 + 0.18 * np.sin(2 * np.pi * (i - 30) / 365.0)
        prev_p = port_congestion[i - 1] if i > 0 else 0.25
        port_congestion[i] = np.clip(0.75 * prev_p + 0.25 * season + np.random.normal(0, 0.06), 0.02, 0.98)
        prev_w = weather_risk[i - 1] if i > 0 else 0.20
        w_season = 0.22 + 0.20 * np.cos(2 * np.pi * (i - 180) / 365.0)
        weather_risk[i] = np.clip(0.65 * prev_w + 0.35 * w_season + np.random.normal(0, 0.07), 0.01, 0.98)

    # Inject controlled supply disruption windows (both in train and last-90-day test window)
    disruption_windows = [
        (85, 102, 0.42),    # Port strike Q1 Yr1
        (240, 255, 0.38),   # Monsoon logistics bottleneck
        (410, 430, 0.48),   # Regional freight disruption Yr2
        (560, 575, 0.35),   # Supplier capacity crunch
        (665, 682, 0.46),   # Test-set severe port congestion shock
        (705, 716, 0.32),   # Test-set moderate weather delay
    ]
    supply_shock_signal = np.zeros(num_days)
    for start_w, end_w, mag in disruption_windows:
        for d in range(start_w, min(end_w, num_days)):
            # Bell-shaped shock ramp
            mid = 0.5 * (start_w + end_w)
            width = max(1.0, (end_w - start_w) / 2.5)
            val = mag * np.exp(-0.5 * ((d - mid) / width) ** 2)
            supply_shock_signal[d] = max(supply_shock_signal[d], val)
            port_congestion[d] = np.clip(port_congestion[d] + 0.75 * val, 0.0, 1.0)
            weather_risk[d] = np.clip(weather_risk[d] + 0.45 * val, 0.0, 1.0)

    records = []
    for sup_id, s_cfg in suppliers.items():
        # Supplier-specific latent health state (AR1)
        sup_backlog = np.zeros(num_days)
        for i in range(num_days):
            prev_b = sup_backlog[i - 1] if i > 0 else s_cfg["capacity_util_base"]
            sup_backlog[i] = np.clip(
                0.80 * prev_b
                + 0.20 * s_cfg["capacity_util_base"]
                + 0.12 * supply_shock_signal[i]
                + np.random.normal(0, 0.035),
                0.35,
                0.99,
            )

        for sku_id, k_cfg in sku_configs.items():
            prev_delay = 0.0
            for i, dt in enumerate(date_range):
                dow = dt.weekday()
                month = dt.month
                is_weekend = 1 if dow >= 5 else 0

                # Order quantity fluctuates with seasonality and demand surges
                seasonal_mult = 1.0 + 0.15 * np.sin(2 * np.pi * i / 365.0)
                order_qty = max(
                    s_cfg["moq"],
                    int(round(k_cfg["base_order_qty"] * seasonal_mult * np.random.uniform(0.75, 1.35))),
                )
                order_qty = min(order_qty, s_cfg["capacity"])

                # Dynamic unit cost (fuel + volume discount + inflation drift)
                vol_discount = 0.96 if order_qty >= 0.6 * s_cfg["capacity"] else 1.0
                unit_cost = round(
                    k_cfg["base_cost"]
                    * s_cfg["base_unit_cost_mult"]
                    * (1.0 + 0.12 * (fuel_price_index[i] - 1.0) + 0.00008 * i)
                    * vol_discount
                    * np.random.uniform(0.985, 1.015),
                    2,
                )

                # Expected delay drivers
                overload_penalty = max(0.0, sup_backlog[i] - 0.80) * 9.0
                port_delay = s_cfg["port_sensitivity"] * (port_congestion[i] ** 1.6) * 5.2
                weather_delay = s_cfg["weather_sensitivity"] * (weather_risk[i] ** 1.5) * 3.8
                shock_delay = (
                    (0.5 + s_cfg["port_sensitivity"]) * supply_shock_signal[i] * 7.5
                    if supply_shock_signal[i] > 0.05
                    else 0.0
                )
                weekend_delay = 0.45 if is_weekend else 0.0
                carryover = 0.28 * prev_delay

                raw_delay = (
                    overload_penalty
                    + port_delay
                    + weather_delay
                    + shock_delay
                    + weekend_delay
                    + carryover
                    + (k_cfg["handling_complexity"] - 1.0) * 0.8
                    + np.random.normal(0, s_cfg["noise_std"])
                )
                delay_days = max(0.0, raw_delay)
                actual_lt = max(1.0, s_cfg["promised_lt"] + delay_days)
                prev_delay = delay_days

                # Labels
                is_delayed = 1 if delay_days >= 1.5 else 0
                if delay_days < 1.5:
                    delay_regime = 0  # On-Time
                elif delay_days < 4.0:
                    delay_regime = 1  # Moderate Delay
                else:
                    delay_regime = 2  # Severe Disruption

                records.append(
                    {
                        "date": dt.strftime("%Y-%m-%d"),
                        "day_of_week": dow,
                        "month": month,
                        "is_weekend": is_weekend,
                        "supplier_id": sup_id,
                        "sku_id": sku_id,
                        "promised_lead_time": s_cfg["promised_lt"],
                        "unit_cost": unit_cost,
                        "fixed_order_cost": s_cfg["fixed_order_cost"],
                        "supplier_capacity": s_cfg["capacity"],
                        "moq": s_cfg["moq"],
                        "order_quantity": order_qty,
                        "supplier_utilization": round(float(sup_backlog[i]), 4),
                        "supplier_reliability_prior": s_cfg["base_reliability"],
                        "port_congestion_index": round(float(port_congestion[i]), 4),
                        "weather_risk_index": round(float(weather_risk[i]), 4),
                        "fuel_price_index": round(float(fuel_price_index[i]), 4),
                        "supply_shock_signal": round(float(supply_shock_signal[i]), 4),
                        "actual_lead_time": round(float(actual_lt), 3),
                        "delay_days": round(float(delay_days), 3),
                        "is_delayed": is_delayed,
                        "delay_regime": delay_regime,
                    }
                )

    df = pd.DataFrame(records)
    return df


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    df = generate_procurement_dataset()
    out_path = "data/procurement_dataset.csv"
    df.to_csv(out_path, index=False)
    print(f"Generated {len(df)} procurement records -> {out_path}")
    print("Delay regime distribution:\n", df["delay_regime"].value_counts().sort_index())
    print("Binary delayed rate:", round(df["is_delayed"].mean(), 4))
