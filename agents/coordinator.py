"""Coordinator: deterministic arbiter over the specialist agents' proposals.

Architecture (see ``agents/base_agent.py``):
    Demand, Inventory and Procurement agents never call each other. Each
    one follows ``observe(sim_state) -> analyze() -> propose()`` and posts
    its proposal to a shared :class:`MessageBus`. This coordinator is the
    single meeting point that reads every proposal for a simulation step,
    resolves disagreements between agents, and emits one unified decision
    dict that the simulation / downstream MILP can act on.

Why deterministic weighted scoring (and not, say, an LLM judge)?
    * Reproducible: given the same proposals and weights, the decision is
      always the same -- a supply-chain decision must be auditable after
      the fact ("which agent won, and why?" must have a numeric answer).
    * Transparent: every proposal gets an explicit score and the winning
      margin/conflicts are reported in the decision, so a bad decision can
      be traced to a specific proposal's confidence/priority/weight.
    * Cheap and dependency-free: this module is standard-library only.
      The heavy optimization (MILP) stays inside the Inventory/Procurement
      agents; the coordinator only *decides when* a re-optimization is
      triggered (``trigger_milp`` in the decision).

Scoring (per proposal)::

    score          = priority_weight * confidence
    weighted_score = domain_weight   * score

``priority_weight`` maps the proposal's priority label
(``low < normal < high < critical``) onto ``0.25 .. 1.0``; ``confidence``
is the proposing agent's own 0..1 certainty. ``domain_weight`` comes from
:meth:`Coordinator.regime_adaptive_weights`: in a Normal regime the
weights favour cost efficiency (demand 0.3 / inventory 0.35 /
procurement 0.35); under Surge/Slump/Disruption the demand weight is
halved and its share handed to inventory+procurement, because avoiding a
stockout (or a glut, in a slump) matters more than shaving forecast cost.

Conflict resolution:
    The canonical conflict is inventory wanting a large reorder while
    procurement only allocates a small quantity (an unfunded reorder).
    When the relative gap between the two quantities exceeds
    ``conflict_threshold`` (default 0.5), the coordinator:

    * in a disruption regime takes the *larger* quantity (risk mitigation:
      under-ordering during a surge is the expensive failure mode), or
    * in a Normal regime takes the weighted-score average of the two
      quantities (a cost-efficiency compromise),

    and then rescales procurement's supplier allocations proportionally to
    the resolved quantity, preserving the supplier mix procurement chose.
    ``conflict_resolved`` is True only when such a conflict was actually
    detected and resolved this cycle.

Decision schema returned by :meth:`run_cycle` / :meth:`arbitrate`::

    {
        "date": ..., "sku_id": ..., "regime": ...,
        "demand":      {"P10": float, "P50": float, "P90": float},
        "inventory":   {"reorder_qty": float,
                        "safety_stock": {"P10": .., "P50": .., "P90": ..}},
        "procurement": {"allocations": [...]},
        "conflict_resolved": bool,
        "weights_used": {"demand": .., "inventory": .., "procurement": ..},
        # diagnostics (extra, always present):
        "trigger_milp": bool,      # disruption / critical / conflict fired
        "conflicts": [...],        # what disagreed, with quantities
        "scores": [...],           # per-proposal priority/confidence scores
        "errors": [...],           # per-agent failures isolated this cycle
    }

The coordinator also subclasses :class:`BaseAgent` (``agent_id=
"coordinator"``) for interface consistency: ``observe``/``analyze`` work
as usual, and ``propose()`` wraps the unified decision back into the
standard proposal schema. It is *not* a specialist agent -- it must never
be registered with itself.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Callable

# Absolute import is the package convention (repo root on sys.path); the
# relative and bare fallbacks keep this module importable when run as a
# script from inside agents/ (``python agents/coordinator.py``), which the
# demo in __main__ relies on.
try:  # pragma: no cover - import-path shim
    from agents.base_agent import BaseAgent, MessageBus, validate_proposal
except ImportError:  # pragma: no cover
    try:
        from .base_agent import BaseAgent, MessageBus, validate_proposal
    except ImportError:  # pragma: no cover
        from base_agent import BaseAgent, MessageBus, validate_proposal

__all__ = [
    "Coordinator",
    "DEFAULT_WEIGHTS",
    "DISRUPTION_WEIGHTS",
    "PRIORITY_WEIGHTS",
]

# Normal-regime domain weights: roughly equal say, slight edge to the two
# agents that commit physical stock/money (inventory, procurement) over
# the forecaster (demand), which only predicts.
DEFAULT_WEIGHTS: dict[str, float] = {
    "demand": 0.3,
    "inventory": 0.35,
    "procurement": 0.35,
}

# Disruption-regime weights (Surge / Slump / Disruption): demand halved,
# freed share split between inventory and procurement. regime_adaptive_
# weights() derives this from whatever base weights are configured, so a
# NON-default configuration shifts proportionally instead of being
# silently replaced by these constants (which are its default result).
DISRUPTION_WEIGHTS: dict[str, float] = {
    "demand": 0.15,
    "inventory": 0.425,
    "procurement": 0.425,
}

# Priority label -> numeric weight. Ordered to match VALID_PRIORITIES in
# base_agent ("low" | "normal" | "high" | "critical"); an unknown label
# falls back to the "normal" weight rather than failing arbitration.
PRIORITY_WEIGHTS: dict[str, float] = {
    "low": 0.25,
    "normal": 0.5,
    "high": 0.75,
    "critical": 1.0,
}

# Domains the coordinator knows how to weigh. Anything else (a future
# agent type) is scored with the mean domain weight -- neutral, so new
# agents participate immediately without a coordinator change.
_DOMAINS = ("demand", "inventory", "procurement")

# Substrings marking a regime as a disruption: risk mitigation should
# outrank cost efficiency. "critical" covers the inventory agent's
# regime taxonomy ("Critical Stockout") reaching the coordinator when no
# demand proposal is present.
_DISRUPTION_MARKERS = ("surge", "slump", "disrupt", "critical")

# Payload key spellings seen across the specialist agents (and plausible
# stub/fake variants), most-preferred first. Duck-typing the reads keeps
# the coordinator working when an agent is a stub or evolves its payload.
_DEMAND_QTY_KEYS = ("required_qty", "required_quantity", "required")
_INVENTORY_QTY_KEYS = (
    "reorder_qty",
    "procurement_order_request_qty",
    "total_reorder_qty",
    "order_qty",
    "qty",
)
_ALLOCATION_QTY_KEYS = (
    "quantity",
    "qty",
    "order_qty",
    "allocated_qty",
    "amount",
    "units",
)


# ---------------------------------------------------------------------------
# Small duck-typing helpers (no agent modules imported, so this file stays
# importable and stdlib-only even when a specialist agent is a stub).
# ---------------------------------------------------------------------------
def _safe_float(value: Any, default: float | None = None) -> float | None:
    """Best-effort float; unconvertible/NaN/bool -> ``default``."""
    if isinstance(value, bool) or value is None:
        return default
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return default if result != result else result  # NaN guard


def _first_value(mapping: Any, *keys: str) -> Any:
    """First present, non-None value among ``keys`` in a dict-like, else None."""
    if not isinstance(mapping, dict):
        return None
    for key in keys:
        if mapping.get(key) is not None:
            return mapping[key]
    return None


def _is_disruption(regime: Any) -> bool:
    """True when ``regime`` names a disruption (case-insensitive)."""
    text = str(regime or "").strip().lower()
    return bool(text) and any(marker in text for marker in _DISRUPTION_MARKERS)


def _classify_regime_z(z: Any) -> str | None:
    """Regime from a demand z-score, mirroring demand_agent.classify_regime.

    ``z >= 1 -> Surge``, ``z <= -1 -> Slump``, otherwise Normal. Returns
    None when no numeric z is available so callers can fall through to
    their default.
    """
    value = _safe_float(z)
    if value is None:
        return None
    if value >= 1.0:
        return "Surge"
    if value <= -1.0:
        return "Slump"
    return "Normal"


def _normalize_weights(weights: dict[str, float] | None) -> dict[str, float]:
    """Merge ``weights`` over DEFAULT_WEIGHTS and normalize to sum to 1.

    Partial overrides are allowed (missing domains keep their default) so
    callers can tune one knob. Unknown keys and negative values raise
    ValueError: a typo'd key like ``"inventroy"`` must fail fast here
    rather than silently not applying.
    """
    merged = dict(DEFAULT_WEIGHTS)
    if weights:
        unknown = set(weights) - set(_DOMAINS)
        if unknown:
            raise ValueError(
                f"unknown weight domain(s) {sorted(unknown)}; "
                f"expected subset of {list(_DOMAINS)}"
            )
        for domain, value in weights.items():
            numeric = _safe_float(value)
            if numeric is None or numeric < 0:
                raise ValueError(
                    f"weight for {domain!r} must be a non-negative number, "
                    f"got {value!r}"
                )
            merged[domain] = numeric
    total = sum(merged.values())
    if total <= 0:
        raise ValueError("domain weights must sum to a positive number")
    return {domain: value / total for domain, value in merged.items()}


class Coordinator(BaseAgent):
    """Deterministic arbiter over Demand/Inventory/Procurement proposals.

    Args:
        weights: Optional domain-weight overrides (keys among
            ``demand``/``inventory``/``procurement``); missing domains
            keep their defaults and the result is normalized to sum 1.
            ``None`` uses :data:`DEFAULT_WEIGHTS`. These are the
            *normal-regime* weights -- see :meth:`regime_adaptive_weights`.
        message_bus: Shared :class:`MessageBus` proposals are collected
            on / read from. A fresh one is created when omitted. Injecting
            a bus lets a simulation share one bus across components.
        agent_id: BaseAgent id stamped by :meth:`propose` (default
            ``"coordinator"``).
        milp_callback: Optional callable invoked with the decision dict
            whenever ``trigger_milp`` fires (disruption regime, a
            critical-priority proposal, or a resolved conflict) -- this is
            how the coordinator "triggers MILP" without depending on any
            optimizer library itself. Failures are recorded in the
            decision's ``errors`` instead of aborting the cycle.
        config: Optional BaseAgent config dict; recognises
            ``conflict_threshold`` (relative quantity gap above which an
            inventory/procurement disagreement counts as a conflict,
            default 0.5).
    """

    def __init__(
        self,
        weights: dict[str, float] | None = None,
        message_bus: MessageBus | None = None,
        agent_id: str = "coordinator",
        milp_callback: Callable[[dict], Any] | None = None,
        config: dict | None = None,
    ) -> None:
        super().__init__(agent_id=agent_id, config=config)
        # Normal-regime base weights; disruption weights are derived from
        # these per cycle (see regime_adaptive_weights).
        self.weights: dict[str, float] = _normalize_weights(weights)
        self.message_bus: MessageBus = (
            message_bus if message_bus is not None else MessageBus()
        )
        self.milp_callback = milp_callback
        # Registered specialist agents, driven in registration order.
        self.agents: list[Any] = []
        # Relative gap |a-b|/max(a,b) above which inventory vs procurement
        # quantities count as conflicting (0.5 = one side wants at least
        # double the other).
        threshold = _safe_float(self.config.get("conflict_threshold"), 0.5)
        self.conflict_threshold: float = (
            threshold if threshold is not None and 0.0 <= threshold <= 1.0 else 0.5
        )
        # Last unified decision (set by run_cycle/arbitrate/propose) and
        # the regime hint derived from the latest observed state.
        self._last_decision: dict[str, Any] | None = None
        self._regime_hint: str | None = None

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------
    def register(self, agent: Any) -> Any:
        """Add a specialist agent to be driven by :meth:`run_cycle`.

        The agent must implement the BaseAgent contract
        (``observe``/``analyze``/``propose``); anything else raises
        TypeError immediately instead of failing mid-cycle. Registering
        the same object twice is a no-op. Returns the agent so calls can
        be chained / used as ``coord.register(DemandAgent())`` inline.

        Register Demand before Procurement if you want procurement to
        receive demand's ``required_qty`` within the same cycle (see
        :meth:`run_cycle`); registration order otherwise does not affect
        the outcome, only which agent is asked first.
        """
        missing = [
            name
            for name in ("observe", "analyze", "propose")
            if not callable(getattr(agent, name, None))
        ]
        if missing:
            raise TypeError(
                f"cannot register {type(agent).__name__}: missing callable "
                f"BaseAgent contract method(s) {missing}"
            )
        if agent is self:
            raise ValueError("the coordinator must not register itself as a specialist")
        if not any(existing is agent for existing in self.agents):
            self.agents.append(agent)
        return agent

    # ------------------------------------------------------------------
    # Regime-adaptive weights
    # ------------------------------------------------------------------
    def regime_adaptive_weights(self, regime: Any) -> dict[str, float]:
        """Domain weights for ``regime``, summing to 1.

        Normal regime: the configured base weights (default
        demand 0.3 / inventory 0.35 / procurement 0.35) -- cost-efficiency
        seeking, forecast trusted relatively more.

        Disruption regime (``Surge``, ``Slump``, ``Disruption``, or a
        critical-stockout style label; matched case-insensitively): the
        demand share is halved and the freed share redistributed to
        inventory and procurement in proportion to their base weights.
        Rationale: in a surge/slump the cost of being wrong about stock
        (stockout penalty or dead inventory) dwarfs forecast-precision
        gains, so the agents that commit stock and supplier capacity get
        the louder vote. With default weights this yields
        demand 0.15 / inventory 0.425 / procurement 0.425
        (:data:`DISRUPTION_WEIGHTS`).
        """
        base = dict(self.weights)
        if not _is_disruption(regime):
            return base

        freed = base["demand"] / 2.0
        base["demand"] -= freed
        others = base["inventory"] + base["procurement"]
        if others > 0:
            base["inventory"] += freed * base["inventory"] / others
            base["procurement"] += freed * base["procurement"] / others
        else:  # both zero: no proportional home for the freed share
            base["inventory"] += freed / 2.0
            base["procurement"] += freed / 2.0
        # Renormalize to absorb any floating-point drift.
        return _normalize_weights(base)

    # ------------------------------------------------------------------
    # BaseAgent contract: observe / analyze / propose
    # ------------------------------------------------------------------
    def observe(self, sim_state: dict) -> None:
        """Store the step's state (BaseAgent) and cache a regime hint.

        The hint (explicit ``regime``/``demand_regime``, else a
        ``regime_z`` classification) lets :meth:`propose` arbitrate
        sensibly even when it is driven through the BaseAgent lifecycle
        instead of :meth:`run_cycle`.
        """
        super().observe(sim_state)
        state = sim_state if isinstance(sim_state, dict) else {}
        hint = _first_value(state, "regime", "demand_regime")
        if hint is None:
            hint = _classify_regime_z(state.get("regime_z"))
        self._regime_hint = str(hint) if hint is not None else None

    def analyze(self) -> None:
        """No-op: the coordinator's "analysis" *is* arbitration.

        Specialist agents think inside ``analyze()``; the coordinator
        thinks when it reads all proposals together, which happens in
        :meth:`arbitrate` (called by :meth:`run_cycle` and
        :meth:`propose`). Keeping this a no-op preserves the shared
        lifecycle without forcing a premature, proposal-less decision.
        """
        return None

    def propose(self) -> dict:
        """Return the unified decision wrapped as a standard proposal.

        If proposals are already on the bus they are arbitrated;
        otherwise, when agents are registered, one full cycle is run on
        the currently observed state. The decision dict becomes the
        proposal ``payload`` (``proposal_type="coordinated_decision"``),
        confidence is the highest weighted score seen this cycle (0.0
        when nothing was proposed), and priority is ``"high"`` exactly
        when the decision triggers MILP.
        """
        if self.message_bus.get_all():
            decision = self.arbitrate()
        elif self.agents:
            decision = self.run_cycle(
                self._sim_state if isinstance(self._sim_state, dict) else {}
            )
        else:
            decision = self.arbitrate()

        confidence = 0.0
        for entry in decision.get("scores", []):
            confidence = max(confidence, float(entry.get("weighted_score", 0.0)))
        return self.build_proposal(
            proposal_type="coordinated_decision",
            payload=dict(decision),
            sku_id=decision.get("sku_id"),
            confidence=round(min(max(confidence, 0.0), 1.0), 4),
            priority="high" if decision.get("trigger_milp") else "normal",
        )

    # ------------------------------------------------------------------
    # Cycle driver
    # ------------------------------------------------------------------
    def run_cycle(self, sim_state: dict | None = None) -> dict:
        """Run one full simulation step and return the unified decision.

        For each registered agent, in registration order:
        ``observe`` -> ``analyze`` -> ``propose``, posting each proposal
        to the message bus. The bus is cleared first so stale proposals
        from a previous step can never leak into this decision.

        Two deliberate behaviours beyond the bare loop:

        * *Intra-cycle enrichment:* after a demand proposal, its
          ``required_qty``/regime are ``setdefault``-ed into the state
          shown to later agents. Procurement needs a required quantity
          to allocate against, and in a real pipeline that number *is*
          demand's output; caller-supplied values always win, so agents
          observe exactly the caller's state when it is complete.
        * *Failure isolation:* an agent that raises in any step, or
          returns an unpostable proposal that cannot be repaired, is
          skipped and recorded under the decision's ``errors`` -- one
          broken (or stubbed-out) specialist must not abort arbitration
          for the others. Arbitration itself is pure/deterministic.
        """
        state: dict[str, Any] = (
            dict(sim_state)
            if isinstance(sim_state, dict)
            else (dict(self._sim_state) if isinstance(self._sim_state, dict) else {})
        )
        self.observe(state)
        self.message_bus.clear()

        # State actually shown to specialists this cycle (enriched copy;
        # self._sim_state keeps the caller's original via observe()).
        cycle_state = dict(state)
        errors: list[dict[str, Any]] = []

        for agent in self.agents:
            agent_label = str(getattr(agent, "agent_id", None) or type(agent).__name__)
            try:
                agent.observe(cycle_state)
                agent.analyze()
                raw_proposal = agent.propose()
            except Exception as exc:  # noqa: BLE001 - isolate, record, continue
                errors.append(
                    {"agent_id": agent_label, "error": f"{type(exc).__name__}: {exc}"}
                )
                continue

            proposal = self._post_proposal(raw_proposal, agent, errors)
            if proposal is None:
                continue

            # Feed demand's output downstream within the same cycle.
            if self._domain_for(proposal, agent) == "demand":
                payload = proposal.get("payload") or {}
                required_qty = _first_value(payload, *_DEMAND_QTY_KEYS)
                if required_qty is not None:
                    cycle_state.setdefault("required_qty", required_qty)
                demand_regime = _first_value(payload, "regime", "demand_regime")
                if demand_regime is not None:
                    cycle_state.setdefault("demand_regime", demand_regime)
                    cycle_state.setdefault("regime", demand_regime)

        decision = self.arbitrate(sim_state=state)
        if errors:
            decision["errors"] = [*decision.get("errors", []), *errors]
        self._last_decision = decision
        return decision

    def _post_proposal(
        self, raw_proposal: Any, agent: Any, errors: list[dict[str, Any]]
    ) -> dict | None:
        """Post one proposal to the bus, repairing a malformed one if possible.

        Real agents emit schema-valid proposals via ``build_proposal``;
        stubs/fakes occasionally omit a key (e.g. no ``timestamp``).
        Rather than dropping their vote, fill the missing standard fields
        with neutral defaults and post the repaired copy. Anything still
        invalid (or not a dict at all) is recorded in ``errors`` and
        skipped. Returns the proposal as posted (or None).
        """
        label = str(getattr(agent, "agent_id", None) or type(agent).__name__)
        proposal = raw_proposal
        if isinstance(proposal, dict) and "agent_id" not in proposal and "payload" not in proposal:
            # A bare payload-shaped dict (e.g. {"P50": 12}) from a minimal
            # fake: wrap it instead of discarding its numbers.
            proposal = {"payload": proposal}

        if isinstance(proposal, dict):
            is_valid, _ = validate_proposal(proposal)
            if not is_valid:
                repaired = dict(proposal)
                payload = repaired.get("payload")
                if not isinstance(payload, dict):
                    payload = {"value": payload} if payload is not None else {}
                    repaired["payload"] = payload
                repaired.setdefault("agent_id", label)
                repaired.setdefault(
                    "timestamp", datetime.now(timezone.utc).isoformat()
                )
                repaired.setdefault(
                    "sku_id", _first_value(payload, "sku_id", "sku")
                )
                repaired.setdefault("proposal_type", "proposal")
                confidence = _safe_float(repaired.get("confidence"))
                repaired["confidence"] = (
                    min(max(confidence, 0.0), 1.0) if confidence is not None else 0.0
                )
                priority = repaired.get("priority")
                if not (isinstance(priority, str) and priority.strip()) and _safe_float(priority) is None:
                    repaired["priority"] = "normal"
                proposal = repaired

        try:
            self.message_bus.post(proposal)  # validates; raises if unrepairable
        except Exception as exc:  # noqa: BLE001 - reported, cycle continues
            errors.append(
                {"agent_id": label, "error": f"unpostable proposal: {exc}"}
            )
            return None
        return proposal

    # ------------------------------------------------------------------
    # Arbitration
    # ------------------------------------------------------------------
    def arbitrate(
        self,
        proposals: Any = None,
        sim_state: dict | None = None,
    ) -> dict:
        """Resolve all proposals into one unified decision dict.

        Args:
            proposals: Proposals to arbitrate. ``None`` (default) reads
                them from the message bus via ``get_all()``. A single
                proposal dict is treated as a one-element list; a plain
                state dict passed positionally is treated as
                ``sim_state`` (both call shapes are supported because
                callers reasonably guess either). The bus is *not*
                cleared here -- :meth:`run_cycle` clears it at the start
                of the next cycle -- so repeated ``arbitrate()`` calls on
                the same bus contents are idempotent.
            sim_state: The step's state, used for ``date``/``sku_id``/
                ``regime`` fallbacks. Defaults to the last observed state.
        """
        state: dict[str, Any] = {}
        if isinstance(proposals, dict) and "agent_id" not in proposals and "payload" not in proposals:
            # arbitrate(sim_state) call shape.
            if sim_state is None:
                sim_state = proposals
            proposals = None
        if isinstance(sim_state, dict):
            state = sim_state
        elif isinstance(self._sim_state, dict):
            state = self._sim_state

        if proposals is None:
            proposal_list = self.message_bus.get_all()
        elif isinstance(proposals, dict):
            proposal_list = [proposals]
        elif isinstance(proposals, (list, tuple)):
            proposal_list = [p for p in proposals if isinstance(p, dict)]
        else:
            proposal_list = []

        # --- target SKU: the decision is per-SKU, so proposals for other
        # SKUs (sku_id=None proposals always count) are excluded.
        sku_id = _first_value(state, "sku_id", "sku")
        if sku_id is None:
            for proposal in proposal_list:
                sku_id = _first_value(
                    proposal, "sku_id"
                ) or _first_value(proposal.get("payload"), "sku_id", "sku")
                if sku_id is not None:
                    break
        def _proposal_sku(proposal: dict) -> Any:
            return _first_value(proposal, "sku_id") or _first_value(
                proposal.get("payload"), "sku_id", "sku"
            )

        considered = [
            p
            for p in proposal_list
            if sku_id is None
            or _proposal_sku(p) is None
            or str(_proposal_sku(p)) == str(sku_id)
        ]

        # --- regime: explicit state wins, then demand's classification,
        # then a regime_z classification, else Normal. The original
        # string is preserved in the output; only weight selection
        # normalizes it.
        demand_rep_pre = self._representatives(considered, state)[0]
        regime: Any = _first_value(state, "regime", "demand_regime")
        if regime is None and demand_rep_pre is not None:
            regime = _first_value(
                demand_rep_pre.get("payload"), "regime", "demand_regime"
            )
        if regime is None:
            regime = _classify_regime_z(state.get("regime_z")) or self._regime_hint or "Normal"
        weights_used = self.regime_adaptive_weights(regime)

        representatives = self._representatives(considered, state, weights_used)
        demand_rep, inventory_rep, procurement_rep = representatives

        scores = [self._score_entry(p, weights_used) for p in considered]

        # --- assemble each domain's slice of the decision --------------
        demand_slice = self._demand_slice(demand_rep)
        safety_stock = self._safety_stock_slice(inventory_rep)
        inventory_qty = self._inventory_qty(inventory_rep)
        allocations = self._procurement_allocations(procurement_rep)
        procurement_qty = self._procurement_qty(procurement_rep, allocations)

        # --- conflict detection & rule-based resolution ----------------
        conflicts, resolved_qty = self._resolve_quantity_conflict(
            inventory_rep=inventory_rep,
            procurement_rep=procurement_rep,
            inventory_qty=inventory_qty,
            procurement_qty=procurement_qty,
            weights_used=weights_used,
            disruption=_is_disruption(regime),
        )
        if resolved_qty is not None and procurement_qty:
            allocations = self._rescale_allocations(
                allocations, procurement_qty, resolved_qty
            )
        reorder_qty = round(
            resolved_qty
            if resolved_qty is not None
            else (inventory_qty if inventory_qty is not None else (procurement_qty or 0.0)),
            2,
        )

        # --- MILP trigger: re-optimize downstream when the regime is
        # disrupted, any winning proposal is critical, inventory reports
        # a critical regime, or a conflict had to be resolved. Plain
        # Normal cycles with agreeing agents stay on the cheap path.
        trigger_milp = bool(
            _is_disruption(regime)
            or conflicts
            or any(
                str((rep or {}).get("priority", "")).strip().lower() == "critical"
                for rep in representatives
            )
            or "critical" in str(
                _first_value(
                    (inventory_rep or {}).get("payload"),
                    "regime",
                    "predicted_regime_label",
                )
                or ""
            ).lower()
        )

        date = _first_value(state, "date")
        if date is None:
            for proposal in considered:
                date = _first_value(proposal.get("payload"), "date")
                if date is not None:
                    break

        decision: dict[str, Any] = {
            "date": str(date) if date is not None else None,
            "sku_id": sku_id,
            "regime": regime,
            "demand": demand_slice,
            "inventory": {
                "reorder_qty": reorder_qty,
                "safety_stock": safety_stock,
            },
            "procurement": {"allocations": allocations},
            "conflict_resolved": bool(conflicts),
            "weights_used": weights_used,
            "trigger_milp": trigger_milp,
            "conflicts": conflicts,
            "scores": scores,
            "errors": [],
        }
        self._last_decision = decision

        # Fire the downstream MILP hook, if one was injected. A callback
        # failure is recorded, never allowed to abort arbitration.
        if trigger_milp and self.milp_callback is not None:
            try:
                self.milp_callback(decision)
            except Exception as exc:  # noqa: BLE001 - reported in decision
                decision["errors"] = [
                    *decision["errors"],
                    {"agent_id": self.agent_id, "error": f"milp_callback: {exc}"},
                ]
        return decision

    # ------------------------------------------------------------------
    # Arbitration helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _domain_for(proposal: dict, agent: Any = None) -> str:
        """Which domain a proposal votes for: demand/inventory/procurement/other.

        The proposing agent's id is the most reliable signal ("demand_
        agent" -> demand); fall back to the proposal type so hand-built
        proposals from unknown ids still classify ("demand_forecast",
        "inventory_replenishment", "procurement_allocation", ...).
        """
        agent_id = str(
            (proposal or {}).get("agent_id")
            or getattr(agent, "agent_id", "")
            or ""
        ).lower()
        proposal_type = str((proposal or {}).get("proposal_type", "")).lower()
        for domain, needles in (
            ("demand", ("demand", "forecast")),
            ("inventory", ("inventory", "replenishment", "reorder")),
            ("procurement", ("procurement", "allocation", "supplier")),
        ):
            haystack = agent_id if domain in agent_id else proposal_type
            if any(needle in haystack for needle in needles):
                return domain
        return "other"

    @staticmethod
    def _priority_weight(proposal: dict) -> float:
        """Numeric [0,1] weight for a proposal's priority field."""
        priority = (proposal or {}).get("priority", "normal")
        numeric = _safe_float(priority)
        if numeric is not None:
            return min(max(numeric, 0.0), 1.0)
        return PRIORITY_WEIGHTS.get(str(priority).strip().lower(), PRIORITY_WEIGHTS["normal"])

    def _score_entry(
        self, proposal: dict, weights_used: dict[str, float]
    ) -> dict[str, Any]:
        """Score one proposal: ``score = priority_weight * confidence``,
        ``weighted_score = domain_weight * score`` (the vote that counts).
        """
        confidence = _safe_float(proposal.get("confidence"), 0.0) or 0.0
        confidence = min(max(confidence, 0.0), 1.0)
        priority_weight = self._priority_weight(proposal)
        score = priority_weight * confidence
        domain = self._domain_for(proposal)
        if domain in weights_used:
            domain_weight = weights_used[domain]
        else:  # neutral voice for unrecognized agent types
            domain_weight = sum(weights_used.values()) / len(weights_used)
        return {
            "agent_id": proposal.get("agent_id"),
            "domain": domain,
            "proposal_type": proposal.get("proposal_type"),
            "priority": proposal.get("priority"),
            "confidence": round(confidence, 4),
            "priority_weight": round(priority_weight, 4),
            "score": round(score, 4),
            "weighted_score": round(domain_weight * score, 4),
        }

    def _representatives(
        self,
        proposals: list[dict],
        sim_state: dict | None = None,
        weights_used: dict[str, float] | None = None,
    ) -> tuple[dict | None, dict | None, dict | None]:
        """Highest-weighted-score proposal per domain (demand, inventory,
        procurement), or None for a silent domain.

        Ties break deterministically -- higher confidence, then
        agent_id, then earliest arrival -- so two runs over the same bus
        contents can never pick different representatives. ``sim_state``
        is accepted for signature symmetry/future thresholds and ignored.
        """
        del sim_state  # reserved for future state-dependent tie-breaking
        weights = weights_used or self.weights
        best: dict[str, tuple[tuple, dict]] = {}
        for index, proposal in enumerate(proposals):
            domain = self._domain_for(proposal)
            if domain not in _DOMAINS:
                continue
            entry = self._score_entry(proposal, weights)
            key = (
                entry["weighted_score"],
                entry["confidence"],
                str(proposal.get("agent_id") or ""),
                -index,
            )
            if domain not in best or key > best[domain][0]:
                best[domain] = (key, proposal)
        return (
            best.get("demand", (None, None))[1],
            best.get("inventory", (None, None))[1],
            best.get("procurement", (None, None))[1],
        )

    @staticmethod
    def _demand_slice(proposal: dict | None) -> dict[str, float]:
        """P10/P50/P90 quantiles from the demand proposal (0.0 if absent)."""
        payload = (proposal or {}).get("payload") or {}
        return {
            "P10": round(_safe_float(_first_value(payload, "P10", "p10"), 0.0) or 0.0, 2),
            "P50": round(_safe_float(_first_value(payload, "P50", "p50"), 0.0) or 0.0, 2),
            "P90": round(_safe_float(_first_value(payload, "P90", "p90"), 0.0) or 0.0, 2),
        }

    @staticmethod
    def _safety_stock_slice(proposal: dict | None) -> dict[str, float]:
        """Safety-stock P10/P50/P90 from the inventory proposal.

        Accepts the inventory agent's ``safety_stock_p*`` /
        ``predicted_ss_p*`` spellings, a nested ``safety_stock`` dict, or
        a scalar ``safety_stock`` (used for all three quantiles).
        """
        payload = (proposal or {}).get("payload") or {}
        nested = payload.get("safety_stock")
        if isinstance(nested, dict):
            source, keys = nested, ("P10", "P50", "P90")
            return {
                label: round(_safe_float(_first_value(source, label, label.lower()), 0.0) or 0.0, 2)
                for label in keys
            }
        scalar = _safe_float(nested)
        result = {
            "P10": _safe_float(_first_value(payload, "safety_stock_p10", "predicted_ss_p10")),
            "P50": _safe_float(_first_value(payload, "safety_stock_p50", "predicted_ss_p50")),
            "P90": _safe_float(_first_value(payload, "safety_stock_p90", "predicted_ss_p90")),
        }
        if scalar is not None and all(v is None for v in result.values()):
            result = {"P10": scalar, "P50": scalar, "P90": scalar}
        return {
            label: round(value if value is not None else 0.0, 2)
            for label, value in result.items()
        }

    @staticmethod
    def _inventory_qty(proposal: dict | None) -> float | None:
        """Reorder quantity wanted by inventory, or None if it didn't say."""
        if proposal is None:
            return None
        payload = proposal.get("payload") or {}
        return _safe_float(_first_value(payload, *_INVENTORY_QTY_KEYS))

    @staticmethod
    def _procurement_allocations(proposal: dict | None) -> list[Any]:
        """Supplier allocations from the procurement proposal (copied).

        The real agent nests them under ``milp_plan``; the wrapper also
        surfaces them top-level. Copied so rescaling during conflict
        resolution never mutates the bus proposal a debugger may inspect.
        """
        if proposal is None:
            return []
        payload = proposal.get("payload") or {}
        candidates = [
            payload.get("allocations"),
            (payload.get("milp_plan") or {}).get("allocations")
            if isinstance(payload.get("milp_plan"), dict)
            else None,
            (payload.get("milp_optimal_plan") or {}).get("allocations")
            if isinstance(payload.get("milp_optimal_plan"), dict)
            else None,
        ]
        for candidate in candidates:
            if isinstance(candidate, list):
                return [dict(a) if isinstance(a, dict) else a for a in candidate]
        return []

    @classmethod
    def _procurement_qty(
        cls, proposal: dict | None, allocations: list[Any]
    ) -> float | None:
        """Total quantity procurement commits to, or None if it didn't say.

        Summed from allocation quantities when allocations exist (the
        authoritative commitment); otherwise an explicit total field on
        the proposal/plan; otherwise 0.0 -- a procurement proposal with
        no allocations commits to nothing, which is exactly what makes an
        inventory reorder "unfunded" downstream.
        """
        if proposal is None:
            return None
        total = 0.0
        seen_qty = False
        for allocation in allocations:
            if isinstance(allocation, dict):
                qty = _safe_float(_first_value(allocation, *_ALLOCATION_QTY_KEYS))
                if qty is not None:
                    total += qty
                    seen_qty = True
        if seen_qty:
            return round(total, 2)
        payload = proposal.get("payload") or {}
        plan = payload.get("milp_plan") if isinstance(payload.get("milp_plan"), dict) else {}
        explicit = _safe_float(
            _first_value(
                payload,
                "required_qty",
                "total_quantity",
                "procurement_qty",
            )
        )
        if explicit is None:
            explicit = _safe_float(
                _first_value(plan, "total_quantity", "required_qty")
            )
        return explicit if explicit is not None else 0.0

    def _resolve_quantity_conflict(
        self,
        *,
        inventory_rep: dict | None,
        procurement_rep: dict | None,
        inventory_qty: float | None,
        procurement_qty: float | None,
        weights_used: dict[str, float],
        disruption: bool,
    ) -> tuple[list[dict[str, Any]], float | None]:
        """Detect the inventory-vs-procurement quantity conflict and resolve it.

        Returns ``(conflicts, resolved_qty)``. ``resolved_qty`` is None
        when there is nothing to resolve (no conflict, or a quantity is
        unknown), so the caller keeps inventory's number untouched.

        Resolution rule (deterministic): in a disruption, MAX -- the
        larger commitment wins because under-ordering then is the costly
        failure. Otherwise the weighted-score average of the two
        quantities, using the two representatives' weighted scores as
        vote shares (falling back to domain weights when a score is 0).
        """
        if inventory_qty is None or procurement_qty is None:
            return [], None
        largest = max(inventory_qty, procurement_qty)
        if largest <= 0:
            return [], None
        gap = abs(inventory_qty - procurement_qty) / largest
        if gap <= self.conflict_threshold:
            return [], None

        if disruption:
            resolved = largest
            rule = "max"
        else:
            inv_entry = self._score_entry(inventory_rep or {}, weights_used)
            proc_entry = self._score_entry(procurement_rep or {}, weights_used)
            inv_share = inv_entry["weighted_score"] or weights_used["inventory"]
            proc_share = proc_entry["weighted_score"] or weights_used["procurement"]
            total_share = inv_share + proc_share
            resolved = (
                inventory_qty * inv_share + procurement_qty * proc_share
            ) / total_share
            rule = "weighted_average"

        conflict = {
            "type": "quantity_mismatch",
            "domains": ["inventory", "procurement"],
            "inventory_qty": round(inventory_qty, 2),
            "procurement_qty": round(procurement_qty, 2),
            "relative_gap": round(gap, 4),
            "rule": rule,
            "resolved_qty": round(resolved, 2),
            "detail": (
                "inventory reorder and procurement allocation disagree "
                f"(relative gap {gap:.2f} > threshold "
                f"{self.conflict_threshold}); resolved by {rule}"
            ),
        }
        return [conflict], round(resolved, 2)

    @staticmethod
    def _rescale_allocations(
        allocations: list[Any], from_total: float, to_total: float
    ) -> list[Any]:
        """Scale allocation quantities from ``from_total`` to ``to_total``.

        Preserves procurement's supplier mix (its domain expertise) while
        honouring the coordinator's resolved total quantity. Allocations
        without a recognised quantity key are passed through unchanged.
        """
        if from_total <= 0:
            return allocations
        factor = to_total / from_total
        scaled: list[Any] = []
        for allocation in allocations:
            if not isinstance(allocation, dict):
                scaled.append(allocation)
                continue
            copy = dict(allocation)
            for key in _ALLOCATION_QTY_KEYS:
                qty = _safe_float(copy.get(key))
                if qty is not None:
                    copy[key] = round(qty * factor, 2)
                    break
            scaled.append(copy)
        return scaled

    # ------------------------------------------------------------------
    # Convenience accessors
    # ------------------------------------------------------------------
    @property
    def last_decision(self) -> dict[str, Any] | None:
        """The most recent unified decision, or None before any cycle."""
        return self._last_decision


# ---------------------------------------------------------------------------
# Demo: run one cycle with the real agents when available, else fakes.
# ---------------------------------------------------------------------------
def _demo_main() -> None:
    """Instantiate Demand/Inventory/Procurement + Coordinator, run one cycle.

    Each real agent is constructed inside try/except (DemandAgent loads
    model files at construction and may legitimately be unavailable);
    any domain whose real agent cannot be built falls back to a small
    in-file fake BaseAgent, so the demo always exercises the full
    arbitration path -- including a deliberate inventory-vs-procurement
    conflict under a Surge regime -- and prints the unified decision.
    """

    class _DemoDemandAgent(BaseAgent):
        """Fake demand agent: Surge forecast, P90 required quantity."""

        def analyze(self) -> None:
            self._regime = "Surge"

        def propose(self) -> dict:
            return self.build_proposal(
                proposal_type="demand_forecast",
                sku_id=self._sim_state.get("sku_id"),
                payload={
                    "regime": "Surge",
                    "P10": 80.0,
                    "P50": 100.0,
                    "P90": 150.0,
                    "required_qty": 150.0,
                },
                confidence=0.8,
                priority="high",
            )

    class _DemoInventoryAgent(BaseAgent):
        """Fake inventory agent: wants a large reorder (conflicts below)."""

        def propose(self) -> dict:
            return self.build_proposal(
                proposal_type="inventory_replenishment",
                sku_id=self._sim_state.get("sku_id"),
                payload={
                    "reorder_qty": 200.0,
                    "safety_stock_p10": 30.0,
                    "safety_stock_p50": 45.0,
                    "safety_stock_p90": 60.0,
                    "regime": "Low Stock",
                    "procurement_order_request_qty": 200.0,
                },
                confidence=0.9,
                priority="critical",
            )

    class _DemoProcurementAgent(BaseAgent):
        """Fake procurement agent: only commits 60 of the 200 requested."""

        def propose(self) -> dict:
            return self.build_proposal(
                proposal_type="procurement_allocation",
                sku_id=self._sim_state.get("sku_id"),
                payload={
                    "allocations": [
                        {"supplier_id": "SUP-A", "quantity": 40.0},
                        {"supplier_id": "SUP-B", "quantity": 20.0},
                    ],
                    "required_qty": 150.0,
                },
                confidence=0.6,
                priority="low",
            )

    def _try_real_agent(domain: str) -> Any | None:
        """Build the real agent for ``domain`` or return None (logged)."""
        try:
            if domain == "demand":
                from agents.demand_agent import DemandAgent

                return DemandAgent()
            if domain == "inventory":
                from agents.inventory_agent import InventoryAgent

                return InventoryAgent()
            from agents.procurement_agent import ProcurementAgent

            return ProcurementAgent()
        except Exception as exc:  # noqa: BLE001 - demo must survive stubs
            print(f"[demo] real {domain} agent unavailable ({exc}); using fake")
            return None

    import json

    coordinator = Coordinator()
    fakes = {
        "demand": _DemoDemandAgent(agent_id="demand_agent"),
        "inventory": _DemoInventoryAgent(agent_id="inventory_agent"),
        "procurement": _DemoProcurementAgent(agent_id="procurement_agent"),
    }
    for domain in _DOMAINS:
        agent = _try_real_agent(domain) or fakes[domain]
        kind = "real" if agent is not fakes[domain] else "fake"
        print(f"[demo] {domain}: using {kind} agent {type(agent).__name__}")
        coordinator.register(agent)

    sim_state = {
        "date": "2026-12-13",
        "sku_id": "SKU-001",
        "regime": "Surge",
        "required_qty": 150.0,
        "demand_regime": "Surge",
    }
    decision = coordinator.run_cycle(sim_state)
    print("[demo] unified decision (agents selected above, sample state):")
    print(json.dumps(decision, indent=2, default=str))

    # Second pass with the fake agents only, on a fresh coordinator: the
    # real specialists need their own fitted feature frames to emit
    # non-zero numbers for a toy state, so this synthetic cycle is what
    # demonstrates weighted scoring + conflict resolution (inventory
    # wants 200, procurement commits 60, regime=Surge => disruption rule
    # takes the max and rescales the supplier allocations to match).
    print("[demo] synthetic conflict cycle (fake agents):")
    synthetic = Coordinator()
    for domain in _DOMAINS:
        synthetic.register(fakes[domain])
    print(json.dumps(synthetic.run_cycle(sim_state), indent=2, default=str))


if __name__ == "__main__":
    _demo_main()
