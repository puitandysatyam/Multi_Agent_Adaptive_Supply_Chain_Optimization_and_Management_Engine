"""Supply-chain agents package.

Exports the shared interface every specialist agent (Demand, Inventory,
Procurement, ...) is built on. Import from here in preference to the
submodule so callers depend on the package's public surface only::

    from agents import BaseAgent, MessageBus
"""

from .base_agent import (
    REQUIRED_PROPOSAL_KEYS,
    VALID_PRIORITIES,
    BaseAgent,
    MessageBus,
    validate_proposal,
)

__all__ = [
    "BaseAgent",
    "MessageBus",
    "validate_proposal",
    "REQUIRED_PROPOSAL_KEYS",
    "VALID_PRIORITIES",
]
