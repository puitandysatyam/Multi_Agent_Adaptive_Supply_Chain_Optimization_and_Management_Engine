"""Procurement Agent wrapper: BaseAgent subclass around the standalone Procurement Agent.

Source logic (unchanged) lives at::

    4th_year_project_Procurement_Agent/src/procurement_agent.py

That module exposes ``ProcurementAgent.generate_procurement_proposal(
    df_feat, target_date, sku_id, required_qty, demand_regime="Normal"
)`` which returns a dict with:

    * ``milp_optimal_plan``        - risk-aware multi-supplier MILP allocation
    * ``naive_cheapest_baseline``  - cheapest-supplier baseline plan
    * ``risk_adjusted_savings_usd`` / ``risk_adjusted_savings_pct``
    * ``supplier_delay_predictions`` - per-supplier risk cards

This wrapper adapts that to the shared agent contract
(``observe`` -> ``analyze`` -> ``propose``) defined in ``agents/base_agent.py``::

    observe(sim_state)   # intake: date, sku_id, required_qty, demand_regime,
                         #        feature_df (optional)
    analyze()            # think:  call generate_procurement_proposal, store result
    propose()            # act:    build a schema-valid proposal dict

The real Procurement Agent is imported lazily inside a try/except so this
module imports cleanly even when the procurement project (or its heavy
dependencies: pandas, scikit-learn, matplotlib, joblib) is unavailable. In
that case a small stub is used that returns an empty plan, so the wrapper
stays functional for tests and offline development.
"""

from __future__ import annotations

import os
import sys
from typing import Any

from agents.base_agent import BaseAgent

# ---------------------------------------------------------------------------
# Resolve the procurement project's src directory relative to this file.
#
#   this file:  <repo>/agents/procurement_agent.py
#   src dir:    <repo>/4th_year_project_Procurement_Agent/src
# ---------------------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
# this file: <repo>/agents/procurement_agent.py  ->  repo root is one level up
_REPO_ROOT = os.path.abspath(os.path.join(_HERE, ".."))
_PROCUREMENT_SRC = os.path.join(
    _REPO_ROOT, "src", "procurement"
)

# ---------------------------------------------------------------------------
# Lazy import of the real Procurement Agent.
#
# We add the src dir to sys.path so the source module's own imports
# (``from features import ...``, ``from cost_optimizer import ...``) resolve.
# Any failure (missing project, missing heavy deps, ...) falls back to a stub
# rather than crashing import time.
# ---------------------------------------------------------------------------
_REAL_AGENT = None  # type: ignore[assignment]
_IMPORT_ERROR: Exception | None = None

try:
    if _PROCUREMENT_SRC not in sys.path:
        sys.path.insert(0, _PROCUREMENT_SRC)
    import procurement_agent as _procurement_module  # type: ignore[import-not-found]

    _REAL_AGENT = _procurement_module.ProcurementAgent
except Exception as _exc:  # noqa: BLE001 - we intentionally swallow to fall back
    _IMPORT_ERROR = _exc
    _REAL_AGENT = None


class _StubProcurementAgent:
    """Stand-in for the real Procurement Agent when it cannot be imported.

    Mirrors just enough of the real interface
    (``generate_procurement_proposal``) that the wrapper keeps working.
    All numbers are zero / empty, flagged with ``_stub: True``.
    """

    def __init__(self, agent_id: str = "procurement_agent"):
        self.agent_id = agent_id
        self.is_trained = False

    def generate_procurement_proposal(
        self,
        df_feat: Any,
        target_date: Any,
        sku_id: Any,
        required_qty: Any,
        demand_regime: str = "Normal",
    ) -> dict[str, Any]:
        empty_plan = {
            "allocations": [],
            "total_risk_adjusted_cost": 0.0,
            "total_direct_cost": 0.0,
            "num_suppliers_used": 0,
            "weighted_expected_lead_time": 0.0,
        }
        return {
            "agent_id": self.agent_id,
            "date": target_date,
            "sku_id": sku_id,
            "demand_regime_input": demand_regime,
            "required_qty": required_qty,
            "supplier_delay_predictions": [],
            "milp_optimal_plan": dict(empty_plan),
            "naive_cheapest_baseline": dict(empty_plan),
            "risk_adjusted_savings_usd": 0.0,
            "risk_adjusted_savings_pct": 0.0,
            "_stub": True,
            "_note": (
                "real Procurement Agent unavailable; stub returned empty plan. "
                f"Import error: {_IMPORT_ERROR}"
            ),
        }


class ProcurementAgent(BaseAgent):
    """Wrap the standalone Procurement Agent in the shared BaseAgent contract.

    Args:
        agent_id: id stamped on every proposal (default ``"procurement_agent"``).
        data_path: path the wrapped agent can train from (stored, not auto-loaded).
        model_path: path the wrapped agent can load a saved bundle from (stored,
            not auto-loaded, so construction never depends on a trained model).
    """

    def __init__(
        self,
        agent_id: str = "procurement_agent",
        data_path: str | None = None,
        model_path: str | None = None,
    ) -> None:
        super().__init__(agent_id=agent_id)

        self.data_path = data_path
        self.model_path = model_path

        # Real agent when import succeeded, stub otherwise.
        if _REAL_AGENT is not None:
            self._agent = _REAL_AGENT(agent_id=agent_id)
            self._use_stub = False
        else:
            self._agent = _StubProcurementAgent(agent_id=agent_id)
            self._use_stub = True

        # Fields pulled out of sim_state during observe().
        self._date: Any = None
        self._sku_id: Any = None
        self._required_qty: Any = None
        self._demand_regime: str = "Normal"
        self._feature_df: Any = None

        # Latest analysis result: dict from generate_procurement_proposal, or None.
        self._proposal: dict[str, Any] | None = None

    # ------------------------------------------------------------------
    # Contract step 1: observe
    # ------------------------------------------------------------------
    def observe(self, sim_state: dict) -> None:
        """Store the latest simulation state for this agent to work on.

        Expected ``sim_state`` keys (all optional except via analyse-time
        validation)::

            date, sku_id, required_qty, demand_regime, feature_df (optional)
        """
        super().observe(sim_state)
        state = sim_state if isinstance(sim_state, dict) else {}
        self._date = state.get("date")
        self._sku_id = state.get("sku_id")
        self._required_qty = state.get("required_qty")
        self._demand_regime = state.get("demand_regime", "Normal") or "Normal"
        # feature_df is optional; callers may pass it in, or it may remain None.
        self._feature_df = state.get("feature_df", None)

    # ------------------------------------------------------------------
    # Contract step 2: analyze
    # ------------------------------------------------------------------
    def analyze(self) -> None:
        """Run the wrapped procurement optimizer on the observed state.

        Calls ``generate_procurement_proposal`` with a feature-engineered
        DataFrame covering the target date and stores the resulting dict on
        ``self._proposal`` for ``propose()`` to package up.
        """
        state = self._sim_state if isinstance(self._sim_state, dict) else {}

        df_feat = state.get("feature_df", self._feature_df)
        target_date = state.get("date", self._date)
        sku_id = state.get("sku_id", self._sku_id)
        required_qty = state.get("required_qty", self._required_qty)
        demand_regime = state.get("demand_regime", self._demand_regime) or "Normal"

        # A feature-engineered DataFrame covering the target date is required.
        if df_feat is None:
            self._proposal = None
            return

        try:
            self._proposal = self._agent.generate_procurement_proposal(
                df_feat,
                target_date,
                sku_id,
                required_qty,
                demand_regime,
            )
        except Exception as exc:  # noqa: BLE001 - degrade gracefully, report via propose
            self._proposal = {
                "_error": f"generate_procurement_proposal failed: {exc}",
                "sku_id": sku_id,
                "date": target_date,
            }

    # ------------------------------------------------------------------
    # Contract step 3: propose
    # ------------------------------------------------------------------
    def propose(self) -> dict:
        """Build a ``procurement_allocation`` proposal from the last analysis.

        Payload carries ``sku_id``, ``milp_plan``, ``baseline``, ``savings``
        and ``allocations`` so the coordinator can compare MILP vs naive and
        read off the per-supplier split.
        """
        prop = self._proposal or {}

        sku_id = prop.get("sku_id") or self._sku_id
        milp_plan = prop.get("milp_optimal_plan") or {}
        baseline = prop.get("naive_cheapest_baseline") or {}
        savings_usd = prop.get("risk_adjusted_savings_usd", 0.0) or 0.0
        savings_pct = prop.get("risk_adjusted_savings_pct", 0.0) or 0.0
        allocations = milp_plan.get("allocations", []) or []

        payload: dict[str, Any] = {
            "sku_id": sku_id,
            "milp_plan": milp_plan,
            "baseline": baseline,
            "savings": {
                "usd": round(float(savings_usd), 2),
                "pct": round(float(savings_pct), 2),
            },
            "allocations": allocations,
        }

        if prop.get("_error"):
            confidence = 0.0
            priority = "low"
        else:
            confidence = 0.4 if self._use_stub else 0.85
            regime = str(self._demand_regime or "Normal").lower()
            priority = "high" if regime in ("surge", "severe") else "normal"

        return self.build_proposal(
            proposal_type="procurement_allocation",
            payload=payload,
            sku_id=sku_id,
            confidence=confidence,
            priority=priority,
        )

    # ------------------------------------------------------------------
    # Convenience accessors
    # ------------------------------------------------------------------
    @property
    def last_proposal(self) -> dict[str, Any] | None:
        """Raw dict returned by ``generate_procurement_proposal`` (or None)."""
        return self._proposal

    @property
    def use_stub(self) -> bool:
        """True when the wrapped agent is the fallback stub, not the real one."""
        return self._use_stub

    def run_day(self, sim_state: dict) -> dict:
        """One-shot observe -> analyze -> propose, returning the proposal dict.

        Handy for tests and scripts that drive the agent step by step.
        """
        self.observe(sim_state)
        self.analyze()
        return self.propose()


__all__ = ["ProcurementAgent"]
