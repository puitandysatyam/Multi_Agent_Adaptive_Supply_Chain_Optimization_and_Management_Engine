"""
Multi-Warehouse Dynamic Inventory & Replenishment MILP Optimizer.

Uses Mixed-Integer Linear Programming (scipy.optimize.milp) to jointly optimize:
- External replenishment order quantity Q_w (and binary reorder trigger y_w) per warehouse
- Lateral transshipment t_{i->j} between warehouses (to relieve stockouts faster than external lead time)
- Expected stockout shortage s_w and holding cost over the planning horizon

Objective Function:
    Minimize  Sum_w [ h_w * H * (0.25 * Q_w + weight * e_w)
                    + K_w * y_w
                    + p_w * s_w ]
              + Sum_{i!=j} [ c_trans * t_{i->j} ]

Subject to:
    1. Inventory Position & Shortage Balance:
       inv_w + in_transit_w + Q_w + Sum_i t_{i->w} - Sum_j t_{w->j} + s_w - e_w = target_stock_w
    2. Warehouse Capacity Cap:
       inv_w + Q_w + Sum_i t_{i->w} - Sum_j t_{w->j} <= Cap_w
    3. Reorder Trigger Linking:
       Q_w <= Cap_w * y_w
    4. Lateral Transshipment Availability:
       Sum_j t_{w->j} <= max(0, inv_w - max(0.6 * ss_p50_w, 0.5 * daily_demand_w))
"""

from typing import Any, Dict, List
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp


REQUIRED_STATE_KEYS = {
    "warehouse_id",
    "current_inventory",
    "in_transit_inventory",
    "daily_demand",
    "capacity",
    "unit_holding_cost",
    "stockout_penalty_cost",
    "ordering_cost",
    "lead_time_days",
    "predicted_ss_p50",
    "predicted_ss_p90",
    "prob_critical_stockout",
}


class MultiWarehouseInventoryOptimizer:
    def __init__(
        self,
        horizon_days: int = 7,
        transshipment_unit_cost: float = 1.45,
        holding_horizon_weight: float = 1.0,
    ):
        if horizon_days < 1:
            raise ValueError("horizon_days must be >= 1.")
        if transshipment_unit_cost < 0:
            raise ValueError("transshipment_unit_cost must be >= 0.")
        if holding_horizon_weight < 0:
            raise ValueError("holding_horizon_weight must be >= 0.")
        self.horizon_days = horizon_days
        self.transshipment_unit_cost = transshipment_unit_cost
        self.holding_horizon_weight = holding_horizon_weight

    @staticmethod
    def _validate_states(warehouse_states: List[Dict[str, Any]]) -> None:
        if not warehouse_states:
            raise ValueError("warehouse_states cannot be empty.")

        seen_ids = set()
        for idx, w in enumerate(warehouse_states):
            missing = REQUIRED_STATE_KEYS - set(w.keys())
            if missing:
                raise ValueError(f"Warehouse state at index {idx} missing keys: {sorted(missing)}")

            wh_id = w["warehouse_id"]
            if wh_id in seen_ids:
                raise ValueError(f"Duplicate warehouse_id '{wh_id}' in warehouse_states.")
            seen_ids.add(wh_id)

            if w["capacity"] <= 0:
                raise ValueError(f"Warehouse '{wh_id}' capacity must be > 0.")
            for nonneg_key in (
                "current_inventory",
                "in_transit_inventory",
                "daily_demand",
                "unit_holding_cost",
                "stockout_penalty_cost",
                "ordering_cost",
                "lead_time_days",
                "predicted_ss_p50",
                "predicted_ss_p90",
            ):
                if w[nonneg_key] < 0:
                    raise ValueError(f"Warehouse '{wh_id}' field '{nonneg_key}' must be >= 0.")
            if not (0.0 <= w["prob_critical_stockout"] <= 1.0):
                raise ValueError(
                    f"Warehouse '{wh_id}' prob_critical_stockout must be in [0, 1], "
                    f"got {w['prob_critical_stockout']}."
                )

    @staticmethod
    def _compute_target_position(w: Dict[str, Any]) -> float:
        p_crit = float(w["prob_critical_stockout"])
        ss_target = (1.0 - p_crit) * float(w["predicted_ss_p50"]) + p_crit * float(w["predicted_ss_p90"])
        return float(w["daily_demand"]) * float(w["lead_time_days"]) + ss_target

    @staticmethod
    def _compute_transship_surplus(w: Dict[str, Any]) -> float:
        retain_floor = max(float(w["predicted_ss_p50"]) * 0.6, float(w["daily_demand"]) * 0.5)
        return max(0.0, float(w["current_inventory"]) - retain_floor)

    def optimize_replenishment(
        self,
        warehouse_states: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Solves the Multi-Warehouse Replenishment & Transshipment MILP."""
        self._validate_states(warehouse_states)
        n = len(warehouse_states)

        # Decision variables:
        # [Q_0..Q_{n-1}, y_0..y_{n-1}, s_0..s_{n-1}, e_0..e_{n-1}, t_{i->j} for i!=j]
        trans_pairs = [(i, j) for i in range(n) for j in range(n) if i != j]
        m = len(trans_pairs)
        num_vars = 4 * n + m

        c = np.zeros(num_vars)
        integrality = np.zeros(num_vars, dtype=int)
        lb = np.zeros(num_vars)
        ub = np.full(num_vars, np.inf)

        targets = []
        for i, w in enumerate(warehouse_states):
            target_pos = self._compute_target_position(w)
            targets.append(target_pos)

            # Objective coefficients
            c[i] = float(w["unit_holding_cost"]) * self.horizon_days * 0.25
            c[n + i] = float(w["ordering_cost"])
            c[2 * n + i] = float(w["stockout_penalty_cost"])
            c[3 * n + i] = float(w["unit_holding_cost"]) * self.horizon_days * self.holding_horizon_weight

            integrality[n + i] = 1  # y_w binary
            ub[i] = float(w["capacity"])
            ub[n + i] = 1.0

        surpluses = [self._compute_transship_surplus(w) for w in warehouse_states]
        for k, (src, _) in enumerate(trans_pairs):
            c[4 * n + k] = self.transshipment_unit_cost
            ub[4 * n + k] = surpluses[src]

        rows = []
        lhs = []
        rhs = []

        for w_idx, w in enumerate(warehouse_states):
            inv_pos_0 = float(w["current_inventory"]) + float(w["in_transit_inventory"])

            # 1. Target balance: Q_w + sum(t_in) - sum(t_out) + s_w - e_w = target_pos - inv_pos_0
            r_bal = np.zeros(num_vars)
            r_bal[w_idx] = 1.0
            r_bal[2 * n + w_idx] = 1.0
            r_bal[3 * n + w_idx] = -1.0
            for k, (src, dst) in enumerate(trans_pairs):
                if dst == w_idx:
                    r_bal[4 * n + k] = 1.0
                elif src == w_idx:
                    r_bal[4 * n + k] = -1.0
            rows.append(r_bal)
            val = targets[w_idx] - inv_pos_0
            lhs.append(val)
            rhs.append(val)

            # 2. Capacity constraint: Q_w + sum(t_in) - sum(t_out) <= max(0, Cap_w - current_inventory)
            r_cap = np.zeros(num_vars)
            r_cap[w_idx] = 1.0
            for k, (src, dst) in enumerate(trans_pairs):
                if dst == w_idx:
                    r_cap[4 * n + k] = 1.0
                elif src == w_idx:
                    r_cap[4 * n + k] = -1.0
            rows.append(r_cap)
            lhs.append(-np.inf)
            rhs.append(max(0.0, float(w["capacity"]) - float(w["current_inventory"])))

            # 3. Reorder trigger linking: Q_w - Cap_w * y_w <= 0
            r_link = np.zeros(num_vars)
            r_link[w_idx] = 1.0
            r_link[n + w_idx] = -max(1.0, float(w["capacity"]))
            rows.append(r_link)
            lhs.append(-np.inf)
            rhs.append(0.0)

            # 4. Outbound transshipment limit: sum(t_out) <= surplus_w
            if m > 0:
                r_out = np.zeros(num_vars)
                for k, (src, _) in enumerate(trans_pairs):
                    if src == w_idx:
                        r_out[4 * n + k] = 1.0
                rows.append(r_out)
                lhs.append(-np.inf)
                rhs.append(surpluses[w_idx])

        A = np.vstack(rows)
        res = milp(
            c=c,
            integrality=integrality,
            bounds=Bounds(lb, ub),
            constraints=LinearConstraint(A, lhs, rhs),
        )
        if not res.success:
            raise RuntimeError(f"Inventory MILP optimization failed: {res.message}")

        x = np.maximum(0.0, res.x)
        Q_raw = x[:n]
        y_opt = np.round(x[n:2 * n]).astype(int)
        s_raw = x[2 * n:3 * n]
        e_raw = x[3 * n:4 * n]
        t_raw = x[4 * n:]

        transshipments = []
        total_trans_cost = 0.0
        for k, (src, dst) in enumerate(trans_pairs):
            if t_raw[k] > 0.5:
                t_cost = float(t_raw[k] * self.transshipment_unit_cost)
                total_trans_cost += t_cost
                transshipments.append({
                    "from": warehouse_states[src]["warehouse_id"],
                    "to": warehouse_states[dst]["warehouse_id"],
                    "qty": round(float(t_raw[k]), 1),
                    "cost": round(t_cost, 2),
                })

        wh_plans = []
        total_ordering_cost = 0.0
        total_holding_cost = 0.0
        total_stockout_cost = 0.0

        for i, w in enumerate(warehouse_states):
            ord_c = float(y_opt[i] * float(w["ordering_cost"]))
            hold_c = float(
                (Q_raw[i] * 0.25 + e_raw[i] * self.holding_horizon_weight)
                * float(w["unit_holding_cost"])
                * self.horizon_days
            )
            short_c = float(s_raw[i] * float(w["stockout_penalty_cost"]))
            total_ordering_cost += ord_c
            total_holding_cost += hold_c
            total_stockout_cost += short_c
            wh_plans.append({
                "warehouse_id": w["warehouse_id"],
                "current_inventory": round(float(w["current_inventory"]), 1),
                "target_inventory_position": round(targets[i], 1),
                "reorder_qty": round(float(Q_raw[i]), 1),
                "reorder_triggered": bool(y_opt[i]),
                "expected_shortage": round(float(s_raw[i]), 1),
                "expected_excess": round(float(e_raw[i]), 1),
                "total_wh_cost": round(ord_c + hold_c + short_c, 2),
            })

        total_cost = total_ordering_cost + total_holding_cost + total_stockout_cost + total_trans_cost
        total_shortage = float(np.sum(s_raw))
        total_target = float(np.sum(targets))
        raw_sl = 100.0 * (1.0 - total_shortage / max(total_target, 1e-6))
        service_level_pct = round(float(np.clip(raw_sl, 0.0, 100.0)), 2)

        return {
            "status": "OPTIMAL",
            "total_cost_usd": round(total_cost, 2),
            "total_ordering_cost": round(total_ordering_cost, 2),
            "total_holding_cost": round(total_holding_cost, 2),
            "total_stockout_cost": round(total_stockout_cost, 2),
            "total_transshipment_cost": round(total_trans_cost, 2),
            "total_reorder_qty": round(float(np.sum(Q_raw)), 1),
            "total_shortage_units": round(total_shortage, 1),
            "expected_service_level_pct": service_level_pct,
            "warehouse_plans": wh_plans,
            "transshipments": transshipments,
        }

    def baseline_static_reorder_policy(
        self,
        warehouse_states: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        Naive static (s, Q) baseline without ML safety-stock adaptation or lateral transshipment.
        Uses fixed 4-day reorder point and independent warehouse ordering.
        """
        self._validate_states(warehouse_states)
        total_ordering = 0.0
        total_holding = 0.0
        total_stockout = 0.0
        total_shortage = 0.0
        total_target = 0.0
        total_reorder_qty = 0.0
        wh_plans = []

        for w in warehouse_states:
            target_pos = self._compute_target_position(w)
            total_target += target_pos

            inv_pos = float(w["current_inventory"]) + float(w["in_transit_inventory"])
            static_rop = 4.0 * float(w["daily_demand"])
            if inv_pos < static_rop:
                q_ord = min(
                    max(0.0, float(w["capacity"]) - float(w["current_inventory"])),
                    4.5 * float(w["daily_demand"]),
                )
            else:
                q_ord = 0.0

            ord_c = float(w["ordering_cost"]) if q_ord > 1e-6 else 0.0
            total_ordering += ord_c
            total_reorder_qty += q_ord

            post_pos = inv_pos + q_ord
            shortage = max(0.0, target_pos - post_pos)
            excess = max(0.0, post_pos - target_pos)

            hold_c = (
                (q_ord * 0.25 + excess * self.holding_horizon_weight)
                * float(w["unit_holding_cost"])
                * self.horizon_days
            )
            short_c = shortage * float(w["stockout_penalty_cost"])

            total_shortage += shortage
            total_holding += hold_c
            total_stockout += short_c
            wh_plans.append({
                "warehouse_id": w["warehouse_id"],
                "current_inventory": round(float(w["current_inventory"]), 1),
                "target_inventory_position": round(target_pos, 1),
                "reorder_qty": round(q_ord, 1),
                "reorder_triggered": bool(q_ord > 1e-6),
                "expected_shortage": round(shortage, 1),
                "expected_excess": round(excess, 1),
                "total_wh_cost": round(ord_c + hold_c + short_c, 2),
            })

        total_cost = total_ordering + total_holding + total_stockout
        raw_sl = 100.0 * (1.0 - total_shortage / max(total_target, 1e-6))
        service_level = round(float(np.clip(raw_sl, 0.0, 100.0)), 2)
        return {
            "status": "STATIC_BASELINE",
            "total_cost_usd": round(total_cost, 2),
            "total_ordering_cost": round(total_ordering, 2),
            "total_holding_cost": round(total_holding, 2),
            "total_stockout_cost": round(total_stockout, 2),
            "total_transshipment_cost": 0.0,
            "total_reorder_qty": round(total_reorder_qty, 1),
            "total_shortage_units": round(total_shortage, 1),
            "expected_service_level_pct": service_level,
            "warehouse_plans": wh_plans,
            "transshipments": [],
        }
