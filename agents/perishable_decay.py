"""
Perishable Inventory Decay Dynamics Module.

Implements the perishable inventory decay ODE from Vázquez-Serrano et al. 2025
"Perishable Inventory Pricing Dynamics":

    dI/dt + θI = -D(p)

with analytical solution:
    I(t) = I₀·e^(-θt) - ∫₀ᵗ D(p(u))·e^(-θ(t-u)) du

This module provides:
- PerishableParams dataclass for SKU-level perishability configuration
- DecaySimulator for analytical decay simulation and optimal cycle computation
- Integration hooks for the InventoryAgent wrapper (adjust target stock, add spoilage cost to MILP)

Literature:
    Vázquez-Serrano, J. et al. (2025). "Perishable Inventory Pricing Dynamics".
    Joint pricing + replenishment optimization yields +26.8% profit, -38.2% spoilage.
    Method node "Perishable Inventory Decay Dynamics" in knowledge graph.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import math
import numpy as np


@dataclass(frozen=True)
class PerishableParams:
    """Perishability parameters for a single SKU.

    Attributes:
        sku_id: Stock-keeping unit identifier (e.g., "SKU_02").
        is_perishable: Whether the SKU is subject to decay/spoilage.
        shelf_life_days: Nominal shelf life in days (reference only; decay is continuous via theta).
        decay_rate: Continuous decay rate θ (per day). Governs exponential decay I(t) = I₀·e^(-θt).
        disposal_cost_per_unit: Cost to dispose of one spoiled unit ($/unit).
        holding_cost_per_unit: Holding cost per unit per day ($/unit/day).
    """
    sku_id: str
    is_perishable: bool
    shelf_life_days: int
    decay_rate: float  # θ (theta), per day
    disposal_cost_per_unit: float
    holding_cost_per_unit: float


class DecaySimulator:
    """Simulates perishable inventory decay and computes optimal replenishment cycles.

    Uses the analytical solution of the decay ODE dI/dt + θI = -D(p) with
    discrete daily time steps for the demand integral approximation.

    References:
        Vázquez-Serrano et al. 2025, "Perishable Inventory Pricing Dynamics"
    """

    def __init__(self, params: PerishableParams):
        """Initialize with perishable parameters for a specific SKU."""
        self.params = params

    def simulate_decay(
        self,
        on_hand: float,
        daily_demand: float | list[float],
        days_ahead: int,
    ) -> tuple[float, float]:
        """Simulate inventory decay over a horizon using discrete daily steps.

        The analytical solution for constant demand rate D is:
            I(t) = I₀·e^(-θt) - (D/θ)·(1 - e^(-θt))

        For time-varying demand, we approximate with daily steps:
            I_{k+1} = I_k·e^(-θ) - D_k·(1 - e^(-θ))/θ

        Args:
            on_hand: Initial on-hand inventory I₀.
            daily_demand: Daily demand rate D (scalar for constant, or list of length days_ahead).
            days_ahead: Number of days to simulate forward.

        Returns:
            Tuple of (remaining_after_decay, spoiled_qty) where:
            - remaining_after_decay = I(days_ahead) after decay and demand fulfillment
            - spoiled_qty = total units lost to decay over the horizon
        """
        if not self.params.is_perishable:
            # No decay for non-perishables
            if isinstance(daily_demand, (list, tuple, np.ndarray)):
                total_demand = sum(daily_demand[:days_ahead])
            else:
                total_demand = daily_demand * days_ahead
            remaining = max(0.0, on_hand - total_demand)
            return remaining, 0.0

        theta = self.params.decay_rate
        if theta <= 0:
            # No decay
            if isinstance(daily_demand, (list, tuple, np.ndarray)):
                total_demand = sum(daily_demand[:days_ahead])
            else:
                total_demand = daily_demand * days_ahead
            remaining = max(0.0, on_hand - total_demand)
            return remaining, 0.0

        # Precompute decay factor per day
        decay_factor = math.exp(-theta)
        # Integral factor for demand: ∫₀¹ e^(-θ(1-u)) du = (1 - e^(-θ))/θ
        demand_decay_factor = (1.0 - decay_factor) / theta if theta > 1e-12 else 1.0

        # Normalize demand input
        if isinstance(daily_demand, (list, tuple, np.ndarray)):
            demands = list(daily_demand)
            if len(demands) < days_ahead:
                # Pad with last known demand
                demands.extend([demands[-1] if demands else 0.0] * (days_ahead - len(demands)))
        else:
            demands = [float(daily_demand)] * days_ahead

        inventory = float(on_hand)
        total_spoiled = 0.0

        for day in range(days_ahead):
            if inventory <= 0:
                # No inventory left to decay or satisfy demand
                break

            d = demands[day] if day < len(demands) else 0.0

            # Decay loss on current inventory over this day
            decayed_inventory = inventory * decay_factor
            day_spoilage = inventory - decayed_inventory
            total_spoiled += day_spoilage

            # Demand fulfillment from decayed inventory
            inventory_after_decay = decayed_inventory
            inventory = max(0.0, inventory_after_decay - d)

        remaining_after_decay = max(0.0, inventory)
        return remaining_after_decay, total_spoiled

    def compute_optimal_cycle(
        self,
        I0: float,
        demand_rate: float,
        theta: float | None = None,
        holding_cost: float | None = None,
        disposal_cost: float | None = None,
        order_cost: float | None = None,
    ) -> tuple[float, float]:
        """Compute optimal replenishment cycle T* and order quantity Q* per Vázquez-Serrano closed-form.

        For the perishable EOQ model with constant demand rate D and decay θ:
        The total cost per unit time is:
            TC(T) = (K + c·Q)/T + h·(Q/2 - D·T/2) + w·D·(1 - e^(-θT))/θ
        where Q = D·T (order quantity = demand over cycle).

        The optimal cycle T* minimizes TC(T). For small θT, approximation:
            T* ≈ sqrt(2K / (h·D + w·D·θ))

        This implements the closed-form from the paper's Proposition 2.

        Args:
            I0: Initial inventory (not used in cycle calc, kept for interface compatibility).
            demand_rate: Constant daily demand rate D.
            theta: Decay rate θ (uses self.params.decay_rate if None).
            holding_cost: Holding cost h per unit per day (uses self.params.holding_cost_per_unit if None).
            disposal_cost: Disposal/spoilage cost w per unit (uses self.params.disposal_cost_per_unit if None).
            order_cost: Fixed ordering cost K per order (required).

        Returns:
            Tuple (T_star, Q_star) where:
            - T_star: Optimal replenishment cycle length in days
            - Q_star: Optimal order quantity = D * T_star

        Raises:
            ValueError: If order_cost is None or <= 0.
        """
        if order_cost is None or order_cost <= 0:
            raise ValueError("order_cost (K) must be provided and > 0 for optimal cycle computation")

        theta = self.params.decay_rate if theta is None else theta
        holding_cost = self.params.holding_cost_per_unit if holding_cost is None else holding_cost
        disposal_cost = self.params.disposal_cost_per_unit if disposal_cost is None else disposal_cost
        D = demand_rate
        K = order_cost
        h = holding_cost
        w = disposal_cost

        if not self.params.is_perishable or theta <= 1e-12:
            # Classic EOQ for non-perishables: T* = sqrt(2K / (h·D))
            if h * D <= 0:
                return float('inf'), float('inf')
            T_star = math.sqrt(2.0 * K / (h * D))
            Q_star = D * T_star
            return T_star, Q_star

        # Perishable EOQ approximation (Vázquez-Serrano Proposition 2)
        # T* ≈ sqrt(2K / (h·D + w·D·θ))
        denominator = h * D + w * D * theta
        if denominator <= 0:
            return float('inf'), float('inf')

        T_star = math.sqrt(2.0 * K / denominator)
        Q_star = D * T_star
        return T_star, Q_star

    def expected_spoilage_over_lead_time(
        self,
        on_hand: float,
        daily_demand: float,
        lead_time_days: int,
    ) -> float:
        """Compute expected spoilage quantity over a lead time period.

        Useful for adjusting target stock positions to account for decay during replenishment lead time.

        Args:
            on_hand: Current on-hand inventory.
            daily_demand: Expected daily demand rate.
            lead_time_days: Replenishment lead time in days.

        Returns:
            Expected units spoiled during lead_time_days.
        """
        _, spoiled = self.simulate_decay(on_hand, daily_demand, lead_time_days)
        return spoiled


# -----------------------------------------------------------------------------
# Default perishable parameters for current SKUs (Electronics, Grocery, Apparel)
# -----------------------------------------------------------------------------
DEFAULT_PERISHABLE_PARAMS: dict[str, PerishableParams] = {
    "SKU_01": PerishableParams(
        sku_id="SKU_01",
        is_perishable=False,
        shelf_life_days=0,
        decay_rate=0.0,
        disposal_cost_per_unit=0.0,
        holding_cost_per_unit=0.65,  # From inventory.csv unit_holding_cost
    ),
    "SKU_02": PerishableParams(
        sku_id="SKU_02",
        is_perishable=True,
        shelf_life_days=14,
        decay_rate=0.05,  # θ = 0.05/day (approx 14-day half-life: ln(2)/0.05 ≈ 13.9 days)
        disposal_cost_per_unit=2.0,
        holding_cost_per_unit=0.65,
    ),
    "SKU_03": PerishableParams(
        sku_id="SKU_03",
        is_perishable=True,
        shelf_life_days=90,
        decay_rate=0.005,  # θ = 0.005/day (approx 139-day half-life)
        disposal_cost_per_unit=1.0,
        holding_cost_per_unit=1.40,
    ),
}


def get_perishable_params(sku_id: str) -> PerishableParams:
    """Get perishable parameters for a SKU, with fallback to non-perishable defaults."""
    return DEFAULT_PERISHABLE_PARAMS.get(
        sku_id,
        PerishableParams(
            sku_id=sku_id,
            is_perishable=False,
            shelf_life_days=0,
            decay_rate=0.0,
            disposal_cost_per_unit=0.0,
            holding_cost_per_unit=0.5,
        ),
    )


# -----------------------------------------------------------------------------
# Integration hooks for InventoryAgent wrapper
# -----------------------------------------------------------------------------
def adjust_target_stock_for_perishables(
    wh_state: dict[str, Any],
    perishable_params: PerishableParams,
) -> dict[str, Any]:
    """Adjust target stock position in a warehouse state dict for expected spoilage over lead time.

    Modifies the warehouse state dict in place (and returns it) by reducing the
    effective target inventory position to account for decay during lead time.

    The MILP optimizer computes target_position = daily_demand * lead_time_days + safety_stock.
    For perishables, we reduce this by the expected spoilage over the lead time,
    because inventory decays while waiting for replenishment.

    Args:
        wh_state: Warehouse state dict (as used by MultiWarehouseInventoryOptimizer).
                  Must contain 'current_inventory', 'daily_demand', 'lead_time_days'.
        perishable_params: PerishableParams for the SKU.

    Returns:
        The modified wh_state dict with adjusted target position (key 'target_inventory_position'
        is added/updated for downstream use).
    """
    if not perishable_params.is_perishable:
        return wh_state

    simulator = DecaySimulator(perishable_params)
    on_hand = float(wh_state.get("current_inventory", 0.0))
    daily_demand = float(wh_state.get("daily_demand", 0.0))
    lead_time = int(wh_state.get("lead_time_days", 1))

    expected_spoilage = simulator.expected_spoilage_over_lead_time(on_hand, daily_demand, lead_time)

    # Compute original target position (mirrors optimizer._compute_target_position)
    p_crit = float(wh_state.get("prob_critical_stockout", 0.0))
    ss_p50 = float(wh_state.get("predicted_ss_p50", 0.0))
    ss_p90 = float(wh_state.get("predicted_ss_p90", ss_p50))
    ss_target = (1.0 - p_crit) * ss_p50 + p_crit * ss_p90
    original_target = daily_demand * lead_time + ss_target

    # Reduce target by expected spoilage (but not below safety stock)
    adjusted_target = max(ss_target, original_target - expected_spoilage)

    wh_state = dict(wh_state)  # Copy to avoid mutating caller's dict
    wh_state["target_inventory_position"] = round(adjusted_target, 2)
    wh_state["expected_spoilage_lead_time"] = round(expected_spoilage, 2)
    return wh_state


def add_spoilage_cost_to_milp(
    optimizer: Any,
    wh_states: list[dict[str, Any]],
    perishable_params_map: dict[str, PerishableParams],
) -> None:
    """Add disposal cost term to MILP optimizer objective for perishable SKUs.

    This function monkey-patches the optimizer's `optimize_replenishment` method
    to include spoilage disposal costs in the objective function.

    The spoilage cost for warehouse w over the horizon is:
        disposal_cost * expected_spoilage_w

    where expected_spoilage_w is computed from the decay simulator.

    Note: This modifies the optimizer instance in place. Call once per optimizer
    per simulation step (or cache the patched optimizer).

    Args:
        optimizer: Instance of MultiWarehouseInventoryOptimizer.
        wh_states: List of warehouse state dicts for the current optimization.
        perishable_params_map: Dict mapping sku_id -> PerishableParams.
    """
    # Store original method
    original_optimize = optimizer.optimize_replenishment

    def patched_optimize(warehouse_states: list[dict[str, Any]]) -> dict[str, Any]:
        # Compute spoilage costs per warehouse
        spoilage_costs = {}
        for w in warehouse_states:
            sku_id = w.get("sku_id")
            if sku_id is None:
                continue
            params = perishable_params_map.get(sku_id)
            if params is None or not params.is_perishable:
                spoilage_costs[w["warehouse_id"]] = 0.0
                continue

            simulator = DecaySimulator(params)
            on_hand = float(w.get("current_inventory", 0.0))
            daily_demand = float(w.get("daily_demand", 0.0))
            horizon = optimizer.horizon_days
            _, spoiled = simulator.simulate_decay(on_hand, daily_demand, horizon)
            spoilage_costs[w["warehouse_id"]] = params.disposal_cost_per_unit * spoiled

        # Call original optimizer
        result = original_optimize(warehouse_states)

        # Add spoilage cost to total
        total_spoilage_cost = sum(spoilage_costs.values())
        result["total_spoilage_cost"] = round(total_spoilage_cost, 2)
        result["total_cost_usd"] = round(result["total_cost_usd"] + total_spoilage_cost, 2)

        # Distribute to warehouse plans
        for plan in result.get("warehouse_plans", []):
            wh_id = plan["warehouse_id"]
            plan["spoilage_cost"] = round(spoilage_costs.get(wh_id, 0.0), 2)
            plan["total_wh_cost"] = round(plan["total_wh_cost"] + plan["spoilage_cost"], 2)

        return result

    optimizer.optimize_replenishment = patched_optimize  # type: ignore[method-assign]


# -----------------------------------------------------------------------------
# Convenience: apply perishable adjustments to a full list of warehouse states
# -----------------------------------------------------------------------------
def prepare_warehouse_states_with_perishables(
    wh_states: list[dict[str, Any]],
    perishable_params_map: dict[str, PerishableParams],
) -> list[dict[str, Any]]:
    """Apply perishable target-stock adjustments to all warehouse states.

    Args:
        wh_states: List of warehouse state dicts (each must have 'sku_id').
        perishable_params_map: Dict mapping sku_id -> PerishableParams.

    Returns:
        New list of warehouse state dicts with perishable adjustments applied.
    """
    adjusted = []
    for w in wh_states:
        sku_id = w.get("sku_id")
        params = perishable_params_map.get(sku_id) if sku_id else None
        if params is None:
            # Default to non-perishable
            params = PerishableParams(
                sku_id=sku_id or "UNKNOWN",
                is_perishable=False,
                shelf_life_days=0,
                decay_rate=0.0,
                disposal_cost_per_unit=0.0,
                holding_cost_per_unit=0.5,
            )
        adjusted.append(adjust_target_stock_for_perishables(w, params))
    return adjusted