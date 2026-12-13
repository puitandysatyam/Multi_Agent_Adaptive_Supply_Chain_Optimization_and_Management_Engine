"""
Multi-Supplier Cost & Delay-Risk Optimization Engine (MILP).

Uses Mixed-Integer Linear Programming (scipy.optimize.milp) to determine optimal
order allocation q_i and binary supplier selection y_i across multiple suppliers
for a given SKU and required demand quantity D_req.

Objective Function:
    Minimize  Sum_i [ c_i * q_i
                    + F_i * y_i
                    + lambda_delay * E[delay_i] * q_i
                    + lambda_risk  * P(severe_delay_i) * c_i * q_i ]

Subject to:
    1. Demand Fulfillment:      Sum_i q_i >= D_req
    2. Capacity Upper Bound:    q_i - Cap_i * y_i <= 0        for all i
    3. MOQ Lower Bound:         MOQ_i * y_i - q_i <= 0        for all i
    4. Diversification Cap:     q_i <= max_share * D_req      (optional risk hedging)
    5. Variable Domains:        q_i >= 0 (continuous/int), y_i in {0, 1}
"""

import numpy as np
from typing import List, Dict, Any
from scipy.optimize import milp, LinearConstraint, Bounds


class MultiSupplierCostOptimizer:
    def __init__(
        self,
        delay_penalty_per_unit_day: float = 1.85,
        severe_risk_weight: float = 0.35,
        max_single_supplier_share: float = 0.70,
    ):
        self.delay_penalty_per_unit_day = delay_penalty_per_unit_day
        self.severe_risk_weight = severe_risk_weight
        self.max_single_supplier_share = max_single_supplier_share

    def optimize_allocation(
        self,
        required_qty: float,
        supplier_quotes: List[Dict[str, Any]],
        enforce_diversification: bool = True,
    ) -> Dict[str, Any]:
        """
        Solves the Multi-Supplier MILP problem.

        Each dict in supplier_quotes contains:
            - supplier_id: str
            - unit_cost: float
            - fixed_order_cost: float
            - capacity: float
            - moq: float
            - predicted_delay_days: float  (from ML delay predictor)
            - prob_severe_delay: float     (from 3-class classifier)
            - predicted_lt_p50: float
            - predicted_lt_p90: float
        """
        n = len(supplier_quotes)
        if n == 0 or required_qty <= 0:
            raise ValueError("Invalid supplier quotes or required quantity.")

        total_cap = sum(s["capacity"] for s in supplier_quotes)
        effective_req = min(required_qty, total_cap)

        # Decision vector x = [q_0, ..., q_{n-1}, y_0, ..., y_{n-1}]
        c = np.zeros(2 * n)
        for i, s in enumerate(supplier_quotes):
            unit_eff_cost = (
                s["unit_cost"]
                + self.delay_penalty_per_unit_day * max(0.0, s["predicted_delay_days"])
                + self.severe_risk_weight * s["prob_severe_delay"] * s["unit_cost"]
            )
            c[i] = unit_eff_cost
            c[n + i] = s["fixed_order_cost"]

        # Integrality: q_i continuous (0), y_i binary (1)
        integrality = np.array([0] * n + [1] * n)

        # Bounds
        lb = np.zeros(2 * n)
        ub = np.zeros(2 * n)
        for i, s in enumerate(supplier_quotes):
            cap_i = s["capacity"]
            if enforce_diversification and n > 1:
                div_cap = max(s["moq"], self.max_single_supplier_share * effective_req)
                ub[i] = min(cap_i, div_cap)
            else:
                ub[i] = cap_i
            ub[n + i] = 1.0

        # Ensure diversification does not make problem infeasible
        if sum(ub[:n]) < effective_req:
            for i, s in enumerate(supplier_quotes):
                ub[i] = s["capacity"]

        # Constraints matrix A
        rows = []
        lhs = []
        rhs = []

        # 1. Demand satisfaction: sum(q_i) >= effective_req and <= effective_req + 1e-3 (exact fulfillment unless MOQ forces slight excess)
        row_dem = np.zeros(2 * n)
        row_dem[:n] = 1.0
        rows.append(row_dem)
        lhs.append(effective_req)
        rhs.append(np.inf)

        # 2. Capacity linking: q_i - Cap_i * y_i <= 0
        for i, s in enumerate(supplier_quotes):
            r = np.zeros(2 * n)
            r[i] = 1.0
            r[n + i] = -ub[i]
            rows.append(r)
            lhs.append(-np.inf)
            rhs.append(0.0)

        # 3. MOQ linking: MOQ_i * y_i - q_i <= 0
        for i, s in enumerate(supplier_quotes):
            r = np.zeros(2 * n)
            r[i] = -1.0
            r[n + i] = s["moq"]
            rows.append(r)
            lhs.append(-np.inf)
            rhs.append(0.0)

        A = np.vstack(rows)
        constraints = LinearConstraint(A, lhs, rhs)
        bounds = Bounds(lb, ub)

        res = milp(c=c, integrality=integrality, bounds=bounds, constraints=constraints)
        if not res.success:
            raise RuntimeError(f"MILP optimization failed: {res.message}")

        x = res.x
        q_opt = np.round(x[:n], 2)
        y_opt = np.round(x[n:]).astype(int)

        allocations = []
        total_direct_cost = 0.0
        total_delay_penalty = 0.0
        total_risk_penalty = 0.0
        weighted_lt = 0.0
        total_q = float(np.sum(q_opt))

        for i, s in enumerate(supplier_quotes):
            qi = float(q_opt[i])
            yi = int(y_opt[i])
            if qi > 0.5 and yi == 1:
                direct = s["unit_cost"] * qi + s["fixed_order_cost"]
                d_pen = self.delay_penalty_per_unit_day * max(0.0, s["predicted_delay_days"]) * qi
                r_pen = self.severe_risk_weight * s["prob_severe_delay"] * s["unit_cost"] * qi
                total_direct_cost += direct
                total_delay_penalty += d_pen
                total_risk_penalty += r_pen
                weighted_lt += (qi / max(total_q, 1e-6)) * s["predicted_lt_p50"]
                allocations.append({
                    "supplier_id": s["supplier_id"],
                    "allocated_qty": round(qi, 1),
                    "share_pct": round(100.0 * qi / max(total_q, 1e-6), 2),
                    "unit_cost": s["unit_cost"],
                    "fixed_order_cost": s["fixed_order_cost"],
                    "predicted_lt_p50": round(s["predicted_lt_p50"], 2),
                    "predicted_lt_p90": round(s["predicted_lt_p90"], 2),
                    "predicted_delay_days": round(s["predicted_delay_days"], 2),
                    "prob_severe_delay": round(s["prob_severe_delay"], 4),
                    "direct_cost": round(direct, 2),
                    "risk_adjusted_cost": round(direct + d_pen + r_pen, 2),
                })

        return {
            "status": "OPTIMAL",
            "required_qty": round(effective_req, 1),
            "allocated_qty": round(total_q, 1),
            "num_suppliers_used": len(allocations),
            "total_direct_cost": round(total_direct_cost, 2),
            "total_delay_penalty": round(total_delay_penalty, 2),
            "total_risk_penalty": round(total_risk_penalty, 2),
            "total_risk_adjusted_cost": round(total_direct_cost + total_delay_penalty + total_risk_penalty, 2),
            "weighted_expected_lead_time": round(weighted_lt, 2),
            "allocations": allocations,
        }

    def baseline_cheapest_single_or_greedy(
        self,
        required_qty: float,
        supplier_quotes: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        Naive baseline: greedily allocates to lowest unit_cost suppliers ignoring delay risk.
        Used to quantify cost & risk reduction of Risk-Aware Multi-Supplier MILP.
        """
        sorted_sups = sorted(supplier_quotes, key=lambda s: s["unit_cost"])
        rem = required_qty
        total_direct = 0.0
        total_delay_pen = 0.0
        total_risk_pen = 0.0
        weighted_lt = 0.0
        allocs = []

        for s in sorted_sups:
            if rem <= 0:
                break
            qty = min(rem, s["capacity"])
            if qty < s["moq"]:
                qty = s["moq"]
            direct = s["unit_cost"] * qty + s["fixed_order_cost"]
            d_pen = self.delay_penalty_per_unit_day * max(0.0, s["predicted_delay_days"]) * qty
            r_pen = self.severe_risk_weight * s["prob_severe_delay"] * s["unit_cost"] * qty
            total_direct += direct
            total_delay_pen += d_pen
            total_risk_pen += r_pen
            allocs.append((s["supplier_id"], qty, s["predicted_lt_p50"]))
            rem -= qty

        tot_q = sum(a[1] for a in allocs)
        weighted_lt = sum((a[1] / max(tot_q, 1e-6)) * a[2] for a in allocs)
        return {
            "total_direct_cost": round(total_direct, 2),
            "total_delay_penalty": round(total_delay_pen, 2),
            "total_risk_penalty": round(total_risk_pen, 2),
            "total_risk_adjusted_cost": round(total_direct + total_delay_pen + total_risk_pen, 2),
            "weighted_expected_lead_time": round(weighted_lt, 2),
            "suppliers_used": [a[0] for a in allocs],
        }


if __name__ == "__main__":
    import os
    import sys
    import pandas as pd

    _SRC_DIR = os.path.dirname(os.path.abspath(__file__))
    PROJECT_ROOT = os.path.abspath(os.path.join(_SRC_DIR, ".."))

    print("=" * 78)
    print("Multi-Supplier Cost & Delay-Risk Optimizer (MILP Engine Demo)")
    print("=" * 78)

    data_path = "data/procurement_dataset.csv"
    if not os.path.exists(data_path):
        data_path = os.path.join(PROJECT_ROOT, "data", "procurement_dataset.csv")

    try:
        df = pd.read_csv(data_path)
        print(f"Loaded existing dataset: '{data_path}' ({len(df)} records)")
        # Test on a scenario date (Severe Port Disruption period: 2025-11-02, SKU_01)
        target_date = "2025-11-02"
        sku = "SKU_01"
        sample_rows = df[(df["date"] == target_date) & (df["sku_id"] == sku)]
        if sample_rows.empty:
            sample_rows = df[df["sku_id"] == sku].tail(4)
        print(f"Evaluating Scenario on Date: {target_date} | SKU: {sku}")
    except Exception as e:
        print(f"Dataset reading fallback ({e}); using baseline quotes.")
        sample_rows = pd.DataFrame()

    if not sample_rows.empty:
        quotes = []
        for _, r in sample_rows.iterrows():
            pred_delay = max(0.0, float(r.get("delay_days", 0.0)))
            severe_prob = 0.85 if pred_delay > 3.0 else (0.35 if pred_delay > 1.0 else 0.05)
            quotes.append({
                "supplier_id": str(r["supplier_id"]),
                "unit_cost": float(r["unit_cost"]),
                "fixed_order_cost": float(r["fixed_order_cost"]),
                "capacity": float(r["supplier_capacity"]),
                "moq": float(r["moq"]),
                "predicted_delay_days": pred_delay,
                "prob_severe_delay": severe_prob,
                "predicted_lt_p50": float(r.get("actual_lead_time", r["promised_lead_time"] + pred_delay)),
                "predicted_lt_p90": float(r.get("actual_lead_time", r["promised_lead_time"] + pred_delay)) + 2.0,
            })
    else:
        quotes = [
            {"supplier_id": "Supplier_Alpha", "unit_cost": 12.50, "fixed_order_cost": 120.0, "capacity": 450.0, "moq": 40.0, "predicted_delay_days": 1.2, "prob_severe_delay": 0.10, "predicted_lt_p50": 6.2, "predicted_lt_p90": 8.0},
            {"supplier_id": "Supplier_Beta", "unit_cost": 14.00, "fixed_order_cost": 95.0, "capacity": 350.0, "moq": 25.0, "predicted_delay_days": 0.2, "prob_severe_delay": 0.02, "predicted_lt_p50": 4.2, "predicted_lt_p90": 5.0},
            {"supplier_id": "Supplier_Gamma", "unit_cost": 10.50, "fixed_order_cost": 210.0, "capacity": 600.0, "moq": 80.0, "predicted_delay_days": 6.5, "prob_severe_delay": 0.78, "predicted_lt_p50": 14.5, "predicted_lt_p90": 18.0},
            {"supplier_id": "Supplier_Delta", "unit_cost": 16.50, "fixed_order_cost": 65.0, "capacity": 220.0, "moq": 10.0, "predicted_delay_days": 0.0, "prob_severe_delay": 0.01, "predicted_lt_p50": 2.5, "predicted_lt_p90": 3.2},
        ]

    required_qty = 380.0
    optimizer = MultiSupplierCostOptimizer(
        delay_penalty_per_unit_day=1.85,
        severe_risk_weight=0.35,
        max_single_supplier_share=0.70,
    )

    milp_result = optimizer.optimize_allocation(required_qty, quotes, enforce_diversification=True)
    baseline_result = optimizer.baseline_cheapest_single_or_greedy(required_qty, quotes)

    print(f"\nOrder Requirement: {required_qty} units")
    print("\n--- Available Supplier Quotes ---")
    for q in quotes:
        print(f"  {q['supplier_id']:16s} | Unit: ${q['unit_cost']:6.2f} | Fixed: ${q['fixed_order_cost']:6.2f} | Cap: {q['capacity']:5.0f} | MOQ: {q['moq']:4.0f} | Exp Delay: {q['predicted_delay_days']:4.1f}d | P(Severe): {q['prob_severe_delay']:6.1%}")

    print("\n--- [1] Naive Cheapest Greedy Allocation ---")
    print(f"  Suppliers Selected: {baseline_result['suppliers_used']}")
    print(f"  Direct Cost:        ${baseline_result['total_direct_cost']:,.2f}")
    print(f"  Delay Penalty:      ${baseline_result['total_delay_penalty']:,.2f}")
    print(f"  Risk Penalty:       ${baseline_result['total_risk_penalty']:,.2f}")
    print(f"  Risk-Adjusted Cost: ${baseline_result['total_risk_adjusted_cost']:,.2f}")
    print(f"  Expected Lead Time: {baseline_result['weighted_expected_lead_time']:.2f} days")

    print("\n--- [2] Risk-Aware Multi-Supplier MILP Allocation ---")
    print(f"  Status:             {milp_result['status']}")
    print(f"  Allocated Qty:      {milp_result['allocated_qty']} units across {milp_result['num_suppliers_used']} suppliers")
    for a in milp_result['allocations']:
        print(f"    - {a['supplier_id']:14s}: {a['allocated_qty']:5.1f} units ({a['share_pct']:5.1f}%) | Direct: ${a['direct_cost']:8.2f} | Risk-Adj: ${a['risk_adjusted_cost']:8.2f} | LT P50: {a['predicted_lt_p50']:4.1f}d")
    print(f"  Direct Cost:        ${milp_result['total_direct_cost']:,.2f}")
    print(f"  Delay Penalty:      ${milp_result['total_delay_penalty']:,.2f}")
    print(f"  Risk Penalty:       ${milp_result['total_risk_penalty']:,.2f}")
    print(f"  Risk-Adjusted Cost: ${milp_result['total_risk_adjusted_cost']:,.2f}")
    print(f"  Expected Lead Time: {milp_result['weighted_expected_lead_time']:.2f} days")

    savings_usd = baseline_result['total_risk_adjusted_cost'] - milp_result['total_risk_adjusted_cost']
    savings_pct = 100.0 * savings_usd / max(baseline_result['total_risk_adjusted_cost'], 1e-6)
    lt_reduction = baseline_result['weighted_expected_lead_time'] - milp_result['weighted_expected_lead_time']

    print("\n--- [3] Optimization Impact vs Greedy Baseline ---")
    print(f"  Risk-Adjusted Cost Savings: ${savings_usd:,.2f} ({savings_pct:+.2f}%)")
    print(f"  Lead Time Reduction:        {lt_reduction:+.2f} days")
    print("=" * 78)

