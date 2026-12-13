"""Shared interface for all supply-chain agents.

Architecture (see project HANDOFF / design notes):
    Each specialist agent (Demand, Inventory, Procurement, ...) follows the
    same three-step contract::

        observe(sim_state)  ->  analyze()  ->  propose() -> dict

    Agents never call each other directly. They ``post()`` proposals to a
    ``MessageBus`` and a coordinator reads them with ``get_all()``. This
    module defines that contract once, so every agent speaks the same
    proposal schema.

Why this shared base class?
---------------------------
* Modularity: each agent owns one domain (forecasting, stock levels,
  ordering, ...) and nothing else. It reads a plain ``sim_state`` dict and
  emits a plain proposal dict -- no agent needs to know another agent's
  internals.
* Debuggability: every proposal carries ``agent_id``, ``timestamp``,
  ``sku_id``, ``confidence`` and ``priority``. When a downstream decision
  looks wrong you can trace exactly which agent proposed it, when, for
  which SKU, and how sure it was. ``validate_proposal()`` catches malformed
  proposals at the bus boundary instead of letting them fail mysteriously
  inside the coordinator.
* Parallel development: because the contract (method signatures + proposal
  schema) is fixed here, different people/agents can build Demand,
  Inventory and Procurement concurrently against stubs, and they will
  plug together without integration surprises.

Standard proposal schema (the dict returned by ``propose()``)::

    {
        "agent_id":      str,        # e.g. "demand_agent"
        "timestamp":     str,        # ISO-8601 UTC, set when built
        "sku_id":        str | None, # SKU the proposal concerns, if any
        "proposal_type": str,        # e.g. "reorder", "forecast", "noop"
        "payload":       dict,       # agent-specific details (numbers, ...)
        "confidence":    float,      # 0.0 .. 1.0
        "priority":      str,        # "low" | "normal" | "high" | "critical"
    }

Only the Python standard library is used, so this file can be imported by
any agent (or test) without extra dependencies.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

__all__ = [
    "BaseAgent",
    "MessageBus",
    "validate_proposal",
    "REQUIRED_PROPOSAL_KEYS",
    "VALID_PRIORITIES",
]

# Keys every proposal must contain. Kept as one module-level constant so the
# schema is defined in exactly one place: BaseAgent builds dicts with these
# keys, validate_proposal() checks for them, and the coordinator can rely on
# them being present.
REQUIRED_PROPOSAL_KEYS = (
    "agent_id",
    "timestamp",
    "sku_id",
    "proposal_type",
    "payload",
    "confidence",
    "priority",
)

# Preferred priority labels, lowest to highest urgency. validate_proposal()
# accepts other non-empty values too (see its docstring), but agents should
# stick to these so the coordinator can sort/compare consistently.
VALID_PRIORITIES = ("low", "normal", "high", "critical")


def _utc_now_iso() -> str:
    """Current UTC time as an ISO-8601 string, e.g. '2026-12-13T10:30:00+00:00'."""
    return datetime.now(timezone.utc).isoformat()


def validate_proposal(proposal: Any) -> tuple[bool, list[str]]:
    """Validate a proposal dict against the standard schema.

    Returns:
        ``(True, [])`` if the proposal is valid, otherwise
        ``(False, [error, ...])`` listing every problem found. Returning the
        errors (instead of raising on the first one) makes debugging faster:
        a malformed proposal shows all of its problems in one message.

    Checks performed:
        * ``proposal`` is a dict containing every key in
          ``REQUIRED_PROPOSAL_KEYS``.
        * ``agent_id`` / ``proposal_type`` are non-empty strings.
        * ``timestamp`` is present and non-empty (string or number).
        * ``sku_id`` is present (``None`` is allowed for proposals that are
          not tied to a single SKU, e.g. a global ``noop``).
        * ``payload`` is a dict (agent-specific content lives inside it, so
          the outer schema stays stable while payloads evolve freely).
        * ``confidence`` is a number in ``[0.0, 1.0]``.
        * ``priority`` is a non-empty string or a number. The preferred
          string labels are in ``VALID_PRIORITIES``.
    """
    errors: list[str] = []

    if not isinstance(proposal, dict):
        return False, [f"proposal must be a dict, got {type(proposal).__name__}"]

    # --- presence of every required key -----------------------------------
    for key in REQUIRED_PROPOSAL_KEYS:
        if key not in proposal:
            errors.append(f"missing required key: {key!r}")

    # From here on, only check values for keys that exist, so a missing key
    # produces one clear error instead of a cascade of KeyErrors.
    if "agent_id" in proposal:
        if not isinstance(proposal["agent_id"], str) or not proposal["agent_id"].strip():
            errors.append("agent_id must be a non-empty string")

    if "timestamp" in proposal:
        ts = proposal["timestamp"]
        if ts is None or (isinstance(ts, str) and not ts.strip()):
            errors.append("timestamp must be a non-empty string or number")

    # sku_id: key must exist (checked above); value may be None/str/int.

    if "proposal_type" in proposal:
        if not isinstance(proposal["proposal_type"], str) or not proposal["proposal_type"].strip():
            errors.append("proposal_type must be a non-empty string")

    if "payload" in proposal:
        if not isinstance(proposal["payload"], dict):
            errors.append(f"payload must be a dict, got {type(proposal['payload']).__name__}")

    if "confidence" in proposal:
        confidence = proposal["confidence"]
        # bool is a subclass of int in Python; exclude it explicitly so that
        # True/False are not silently accepted as 1.0/0.0 confidences.
        if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
            errors.append("confidence must be a number in [0.0, 1.0]")
        elif not 0.0 <= float(confidence) <= 1.0:
            errors.append(f"confidence must be in [0.0, 1.0], got {confidence!r}")

    if "priority" in proposal:
        priority = proposal["priority"]
        if isinstance(priority, str):
            if not priority.strip():
                errors.append("priority must be a non-empty string")
        elif isinstance(priority, bool) or not isinstance(priority, (int, float)):
            errors.append(
                "priority must be a non-empty string "
                f"(preferred: {', '.join(VALID_PRIORITIES)}) or a number"
            )

    return (not errors), errors


class BaseAgent:
    """Base class every supply-chain agent inherits from.

    Subclasses override :meth:`analyze` (domain logic) and :meth:`propose`
    (turn the analysis into a proposal dict). ``observe`` is provided here
    and rarely needs overriding: it simply stores the latest ``sim_state``.

    Lifecycle per simulation step (driven by the coordinator)::

        agent.observe(sim_state)   # intake: what the world looks like now
        agent.analyze()            # think:    run domain logic on it
        proposal = agent.propose() # act:      emit a structured proposal
        bus.post(proposal)         # hand off to coordinator / other agents

    Because ``propose()`` has a default implementation that returns a valid
    ``"noop"`` proposal, a bare ``BaseAgent`` can be instantiated in tests
    before any subclass logic exists -- which is what makes parallel
    development against stubs practical.

    Args:
        agent_id: Unique, human-readable id stamped onto every proposal,
            e.g. ``"demand_agent"``. This is what makes proposals traceable.
        config: Optional agent-specific settings dict (thresholds, model
            paths, ...). Stored as-is (or ``{}`` when omitted); subclasses
            read their own keys from it. Keeping config out of the base
            class is what lets each agent tune itself independently.
    """

    def __init__(self, agent_id: str, config: dict | None = None) -> None:
        self.agent_id = agent_id
        self.config: dict = config if config is not None else {}
        # Latest observed simulation state. Private by convention: subclasses
        # read it during analyze() via self._sim_state, but the coordinator
        # interacts only through observe().
        self._sim_state: dict = {}

    # ------------------------------------------------------------------
    # Contract step 1: observe
    # ------------------------------------------------------------------
    def observe(self, sim_state: dict) -> None:
        """Store the latest simulation state for this agent to work on.

        A (shallow) copy is stored so later mutation of the caller's dict
        cannot silently change what this agent analysed -- important when
        debugging a step after the simulation has already moved on.
        """
        self._sim_state = dict(sim_state) if isinstance(sim_state, dict) else sim_state

    # ------------------------------------------------------------------
    # Contract step 2: analyze (override in subclasses)
    # ------------------------------------------------------------------
    def analyze(self) -> None:
        """Run this agent's domain logic on the observed state.

        Default implementation does nothing. Subclasses override this,
        read ``self._sim_state`` (and ``self.config``), and typically store
        their intermediate result on ``self`` (e.g. ``self._forecast``) for
        :meth:`propose` to package up. Keeping analysis and proposal
        separate means the thinking can be unit-tested without involving
        the message bus or the coordinator.
        """
        return None

    # ------------------------------------------------------------------
    # Contract step 3: propose (override in subclasses)
    # ------------------------------------------------------------------
    def propose(self) -> dict:
        """Return this agent's proposal for the current step.

        Default implementation returns a ``"noop"`` proposal (empty payload,
        zero confidence), which is always schema-valid. Subclasses override
        this and should build their result with :meth:`build_proposal` so
        the standard schema (agent_id, timestamp, ...) is filled in
        consistently instead of being hand-assembled differently per agent.
        """
        return self.build_proposal(proposal_type="noop", payload={}, confidence=0.0)

    # ------------------------------------------------------------------
    # Helper: assemble a schema-valid proposal
    # ------------------------------------------------------------------
    def build_proposal(
        self,
        proposal_type: str,
        payload: dict | None = None,
        sku_id: Any = None,
        confidence: float = 0.0,
        priority: str = "normal",
    ) -> dict:
        """Assemble a proposal dict with the standard schema filled in.

        Subclasses call this from their own ``propose()``::

            def propose(self):
                return self.build_proposal(
                    proposal_type="reorder",
                    sku_id="SKU-123",
                    payload={"order_qty": 40, "supplier": "A"},
                    confidence=0.82,
                    priority="high",
                )

        ``timestamp`` is stamped here (not passed in) so every proposal is
        timed at creation, which keeps multi-agent traces easy to follow.
        """
        return {
            "agent_id": self.agent_id,
            "timestamp": _utc_now_iso(),
            "sku_id": sku_id,
            "proposal_type": proposal_type,
            "payload": payload if payload is not None else {},
            "confidence": float(confidence),
            "priority": priority,
        }


class MessageBus:
    """In-memory mailbox that decouples agents from each other.

    Agents ``post()`` proposals; the coordinator (or any other consumer)
    reads them with ``get_all()`` and clears the bus between simulation
    steps with ``clear()``. Agents therefore never import or call each
    other directly -- the bus is the only meeting point, which keeps every
    agent independently runnable and testable.

    Proposals are validated on ``post()``: an invalid proposal raises
    ``ValueError`` immediately, at the moment it is produced, rather than
    failing later inside the coordinator. That fail-fast behaviour is a
    deliberate debuggability choice.
    """

    def __init__(self) -> None:
        self._proposals: list[dict] = []

    def post(self, proposal: dict) -> None:
        """Validate and enqueue one proposal dict.

        Raises:
            ValueError: if ``proposal`` does not match the standard schema
                (see :func:`validate_proposal`); the message lists every
                problem found.
        """
        is_valid, errors = validate_proposal(proposal)
        if not is_valid:
            raise ValueError(
                "invalid proposal from "
                f"{proposal.get('agent_id') if isinstance(proposal, dict) else '?'}: "
                + "; ".join(errors)
            )
        self._proposals.append(proposal)

    def get_all(self) -> list[dict]:
        """Return all queued proposals, oldest first.

        A copy of the internal list is returned so callers may sort, filter
        or mutate the result without disturbing the bus, and so a later
        ``clear()`` does not empty a list someone is still holding.
        """
        return list(self._proposals)

    def clear(self) -> None:
        """Drop all queued proposals (typically after the coordinator has
        consumed them for the current simulation step)."""
        self._proposals.clear()
