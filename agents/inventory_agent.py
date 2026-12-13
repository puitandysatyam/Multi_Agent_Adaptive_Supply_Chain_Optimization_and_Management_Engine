"""Inventory Agent wrapper: BaseAgent subclass around the standalone Inventory Agent.

Source logic (unchanged) lives at::

    4th_year_project_Inventory_Agent/src/inventory_agent.py
    4th_year_project_Inventory_Agent/src/inventory_optimizer.py
    4th_year_project_Inventory_Agent/src/features.py

The upstream ``InventoryAgent`` provides:

* a 3-class regime classifier (Healthy / Low Stock / Critical Stockout)
  plus conformalized P10/P50/P90 safety-stock quantile regressors
  (``histgb`` backend, or an optional PyTorch ``deep_multitask`` backend),
  exposed as ``predict_batch_risk(df, backend=...)`` /
  ``predict_warehouse_risk(row, backend=...)``;
* a multi-warehouse MILP replenishment + lateral-transshipment optimizer
  (``src/inventory_optimizer.MultiWarehouseInventoryOptimizer``);
* ``generate_inventory_proposal(df_feat, target_date, sku_id, backend=...)``
  which runs prediction for every warehouse of one SKU on one date and
  then solves the MILP, returning ``warehouse_risk_predictions``,
  ``milp_optimal_plan`` (per-warehouse ``warehouse_plans`` +
  ``transshipments`` + ``total_reorder_qty``) and
  ``procurement_order_request_qty``;
* ``load(model_dir)`` / ``save(model_dir)`` for the joblib bundle
  ``inventory_agent_models.joblib``.

This wrapper adapts that to the shared contract in ``agents/base_agent.py``::

    observe(sim_state)   # intake: date, sku_id, warehouse_id (optional),
                         #        features DataFrame (see below)
    analyze()            # think:  predict + MILP-optimize, store result
    propose()            # act:    build_proposal("inventory_replenishment", ...)

``sim_state`` keys accepted by :meth:`observe`:

* ``date`` (required for the full MILP path; otherwise derived from the
  first row of the features frame when it has a ``date`` column),
* ``sku_id`` (same derivation rule for ``sku_id``),
* ``warehouse_id`` (optional -- see "which warehouse" below),
* a features DataFrame under any of ``features``, ``feature_df``,
  ``features_df``, ``df_feat``, ``features_dataframe``, ``inventory_df``,
  ``data`` or ``df``. The frame may already carry the 55 engineered
  feature columns expected by the trained upstream model, *or* the raw
  columns needed by upstream ``features.create_features`` (in which case
  ``create_features`` is applied here). Note ``create_features`` needs
  history (lags/rolling windows), so a multi-day frame works best.

Which warehouse does the proposal describe?
    The MILP always optimizes the whole warehouse network for the SKU.
    If ``warehouse_id`` is given, the singular payload fields
    (``reorder_qty``, safety stocks, ``regime``) describe that warehouse.
    If it is omitted, they describe the highest-risk warehouse
    (max ``prob_critical_stockout``) -- the one a coordinator should look
    at first -- while ``transshipments`` and
    ``procurement_order_request_qty`` remain network totals. The full
    per-warehouse plans/cards are also included in the payload
    (``warehouse_plans``, ``warehouse_risk_predictions``) so nothing is
    lost by the singular-field summary.

Robustness / lazy loading:
    This module imports with the standard library only. The upstream
    agent (pandas / scikit-learn / scipy / seaborn, and torch via its
    deep-multitask module) is imported lazily on the first
    :meth:`analyze` call, inside try/except. If the upstream project or
    any of its dependencies (or the saved model bundle) is unavailable,
    a small stub mirroring the upstream result shape is used instead and
    ``use_stub`` / ``load_error`` / ``analysis_error`` say so; the
    resulting proposal is a zeroed placeholder with ``confidence=0.0``
    and ``priority="low"`` rather than invented numbers.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

# BaseAgent is normally imported absolutely (repo root on sys.path, as in
# demand_agent.py); fall back to the relative import for package loads
# done from inside the agents/ directory.
try:  # pragma: no cover - import-path shim, exercised implicitly
    from agents.base_agent import BaseAgent
except ImportError:  # pragma: no cover
    from .base_agent import BaseAgent

__all__ = ["InventoryAgent", "AutoRetrainConfig"]


# ---------------------------------------------------------------------------
# Auto-Retrain Configuration
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class AutoRetrainConfig:
    """Configuration for automatic model retraining on concept drift detection.

    Attributes:
        drift_threshold_multiplier: Multiplier for the Hoeffding threshold.
            Drift is considered significant when mean_curr_error > mean_prev_error
            + drift_threshold_multiplier * hoeffding_threshold. Default 1.5.
        min_samples_for_retrain: Minimum number of new samples (days * warehouses)
            accumulated since last training before a retrain is allowed. Default 60.
        retrain_cooldown_days: Minimum days between consecutive retrains.
            Prevents excessive retraining on transient drift signals. Default 30.
        test_days: Size of the recent window (in days) to use for retraining.
            The retrain window will be 2 * test_days to ensure enough data.
            Default 90 (so 180-day retrain window).
    """
    drift_threshold_multiplier: float = 1.5
    min_samples_for_retrain: int = 60
    retrain_cooldown_days: int = 30
    test_days: int = 90


# ---------------------------------------------------------------------------
# Paths (resolved relative to this file, not the cwd, so the wrapper works
# regardless of where the coordinator is launched from):
#
#   this file:           <repo>/agents/inventory_agent.py
#   inventory project:   <repo>/4th_year_project_Inventory_Agent/
#   upstream sources:    <repo>/4th_year_project_Inventory_Agent/src/
#   default model bundle:<repo>/4th_year_project_Inventory_Agent/models/inventory_agent/
# ---------------------------------------------------------------------------
_REPO_ROOT = Path(__file__).resolve().parent.parent
_INVENTORY_PROJECT_ROOT = _REPO_ROOT / "src" / "inventory"
_INVENTORY_SRC_DIR = _INVENTORY_PROJECT_ROOT
_DEFAULT_MODEL_DIR = _REPO_ROOT / "models" / "inventory_agent"
_DEFAULT_DEEP_CHECKPOINT = (
    _REPO_ROOT / "models" / "deep_multitask" / "deep_inventory_net.pth"
)
_MODEL_BUNDLE_FILENAME = "inventory_agent_models.joblib"

# sim_state keys under which the features DataFrame may be passed, in
# priority order. "features" is the documented key; the rest are aliases
# used by sibling agents / scripts (feature_df, df_feat, ...).
_FEATURES_FRAME_KEYS = (
    "features",
    "feature_df",
    "features_df",
    "df_feat",
    "features_dataframe",
    "inventory_df",
    "data",
    "df",
)

# Raw columns required by upstream features.create_features (mirrors
# REQUIRED_RAW_COLUMNS in src/features.py). Used only to decide whether
# create_features can be applied to a raw frame; if it cannot, the frame
# is passed through unchanged and the upstream agent (or the stub) decides.
_RAW_REQUIRED_COLUMNS = {
    "date",
    "day_of_week",
    "month",
    "is_weekend",
    "warehouse_id",
    "sku_id",
    "beginning_inventory",
    "incoming_replenishment",
    "daily_demand",
    "ending_inventory",
    "in_transit_inventory",
    "warehouse_capacity",
    "unit_holding_cost",
    "stockout_penalty_cost",
    "ordering_cost",
    "lead_time_days",
    "demand_volatility_index",
    "supply_disruption_signal",
    "target_safety_stock",
    "is_stockout_risk",
}

# Columns the MILP optimizer needs per warehouse (mirrors the state dict
# built in upstream generate_inventory_proposal). Used by the fallback
# predict+optimize path when no date/sku is available for the full call.
_OPTIMIZER_STATE_COLUMNS = (
    "ending_inventory",
    "in_transit_inventory",
    "daily_demand",
    "warehouse_capacity",
    "unit_holding_cost",
    "stockout_penalty_cost",
    "ordering_cost",
    "lead_time_days",
    "predicted_ss_p50",
    "predicted_ss_p90",
    "prob_critical_stockout",
)


# ---------------------------------------------------------------------------
# Small duck-typing helpers (no pandas import at module level, so this
# module stays importable in environments without the ML stack).
# ---------------------------------------------------------------------------
def _safe_float(value: Any, default: float = 0.0) -> float:
    """Best-effort float conversion; NaN/unconvertible -> ``default``."""
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    # NaN != NaN; treat it like a missing value instead of emitting it.
    if result != result:
        return default
    return result


def _row_value(row: Any, column: str, default: Any = None) -> Any:
    """Read ``column`` from a dict / pandas Series / object row."""
    try:
        if hasattr(row, "get"):
            value = row.get(column, default)  # dict and pandas Series both have .get
        else:
            value = row[column]
    except Exception:  # noqa: BLE001 - any row type we cannot read is "missing"
        return default
    return default if value is None else value


def _is_frame(obj: Any) -> bool:
    """True for pandas-like frames (has columns + iterrows), without importing pandas."""
    return hasattr(obj, "columns") and hasattr(obj, "iterrows")


def _as_frame(obj: Any) -> Any:
    """Coerce lists/dicts of rows to a DataFrame when pandas is available.

    Frames pass through untouched; anything else is returned as-is so the
    upstream agent (or the stub) surfaces its own error, which analyze()
    then converts into a placeholder proposal.
    """
    if obj is None or _is_frame(obj):
        return obj
    if isinstance(obj, (list, tuple, dict)):
        try:
            import pandas as pd

            return pd.DataFrame([obj] if isinstance(obj, dict) else list(obj))
        except Exception:  # noqa: BLE001 - pandas missing: return obj unchanged
            return obj
    return obj


def _first_row_value(frame: Any, column: str) -> Any:
    """First row's ``column`` value from a frame, or None if unavailable/empty."""
    if not _is_frame(frame):
        return None
    try:
        if len(frame) == 0 or column not in frame.columns:
            return None
        return _row_value(frame.iloc[0], column)
    except Exception:  # noqa: BLE001
        return None


def _resolve_existing_path(path: str | Path) -> Path:
    """Resolve a possibly-relative model path against cwd, repo, inventory project.

    Absolute paths are returned as-is. Relative paths are tried against
    the current working directory first (the usual convention), then the
    repo root, then the inventory project root -- so both
    ``models/inventory_agent`` style paths and repo-relative paths work.
    """
    candidate = Path(path).expanduser()
    if candidate.is_absolute():
        return candidate
    for base in (Path.cwd(), _REPO_ROOT, _INVENTORY_PROJECT_ROOT):
        joined = base / candidate
        if joined.exists():
            return joined
    return candidate


# ---------------------------------------------------------------------------
# Stub upstream agent.
#
# Mirrors just enough of the real InventoryAgent interface
# (predict_batch_risk / predict_warehouse_risk /
# generate_inventory_proposal) -- with the same result-dict shape -- so
# the wrapper's analyze()/propose() code path is identical whether the
# real agent or this placeholder is underneath. All quantities are zero
# and flagged "_stub": True; propose() additionally drops confidence to
# 0.0 whenever the stub (or an analysis error) is in play.
# ---------------------------------------------------------------------------
class _StubInventoryAgent:
    """Stand-in used only when the real Inventory Agent cannot be loaded."""

    def __init__(self, agent_id: str = "inventory_agent"):
        self.agent_id = agent_id
        self.is_trained = False
        self.feature_cols: list[str] = []
        self.class_names = ["Healthy", "Low Stock", "Critical Stockout"]
        self.optimizer = None

    @staticmethod
    def _zero_card(warehouse_id: Any) -> dict[str, Any]:
        return {
            "warehouse_id": warehouse_id,
            "predicted_regime_id": 0,
            "predicted_regime_label": "Healthy",
            "prob_healthy": 1.0,
            "prob_low_stock": 0.0,
            "prob_critical_stockout": 0.0,
            "predicted_ss_p10": 0.0,
            "predicted_ss_p50": 0.0,
            "predicted_ss_p90": 0.0,
            "uncertainty_band_units": 0.0,
        }

    def predict_batch_risk(self, df_rows: Any, backend: str = "histgb") -> list[dict[str, Any]]:
        cards: list[dict[str, Any]] = []
        if _is_frame(df_rows):
            for _, row in df_rows.iterrows():
                cards.append(self._zero_card(_row_value(row, "warehouse_id", "WH_Central")))
        elif isinstance(df_rows, (list, tuple)):
            for row in df_rows:
                cards.append(self._zero_card(_row_value(row, "warehouse_id", "WH_Central")))
        return cards

    def predict_warehouse_risk(self, row_features: Any, backend: str = "histgb") -> dict[str, Any]:
        cards = self.predict_batch_risk(row_features, backend=backend)
        return cards[0] if cards else self._zero_card("WH_Central")

    def generate_inventory_proposal(
        self,
        df_feat: Any,
        target_date: Any,
        sku_id: Any,
        backend: str = "histgb",
    ) -> dict[str, Any]:
        # Keep only rows matching the requested date/SKU when those
        # columns exist; frames without them (pure feature matrices)
        # contribute all their rows. String-prefix date comparison
        # avoids needing pandas to compare timestamps.
        cards: list[dict[str, Any]] = []
        plans: list[dict[str, Any]] = []
        rows: list[Any] = []
        if _is_frame(df_feat):
            rows = [row for _, row in df_feat.iterrows()]
        elif isinstance(df_feat, (list, tuple)):
            rows = list(df_feat)

        wanted_date = str(target_date)[:10] if target_date is not None else None
        for row in rows:
            row_date = _row_value(row, "date")
            if wanted_date and row_date is not None and str(row_date)[:10] != wanted_date:
                continue
            row_sku = _row_value(row, "sku_id")
            if sku_id is not None and row_sku is not None and str(row_sku) != str(sku_id):
                continue
            warehouse_id = _row_value(row, "warehouse_id", "WH_Central")
            cards.append(self._zero_card(warehouse_id))
            plans.append(
                {
                    "warehouse_id": warehouse_id,
                    "current_inventory": _safe_float(_row_value(row, "ending_inventory")),
                    "target_inventory_position": 0.0,
                    "reorder_qty": 0.0,
                    "reorder_triggered": False,
                    "expected_shortage": 0.0,
                    "expected_excess": 0.0,
                    "total_wh_cost": 0.0,
                }
            )

        empty_plan = {
            "status": "STUB",
            "total_cost_usd": 0.0,
            "total_ordering_cost": 0.0,
            "total_holding_cost": 0.0,
            "total_stockout_cost": 0.0,
            "total_transshipment_cost": 0.0,
            "total_reorder_qty": 0.0,
            "total_shortage_units": 0.0,
            "expected_service_level_pct": 0.0,
            "warehouse_plans": plans,
            "transshipments": [],
        }
        return {
            "agent_id": self.agent_id,
            "date": str(target_date) if target_date is not None else None,
            "sku_id": sku_id,
            "backend": backend,
            "warehouse_risk_predictions": cards,
            "milp_optimal_plan": empty_plan,
            "static_baseline_plan": dict(empty_plan),
            "cost_savings_usd": 0.0,
            "cost_savings_pct": 0.0,
            "procurement_order_request_qty": 0.0,
            "_stub": True,
        }


# ---------------------------------------------------------------------------
# Lazy loading of the upstream Inventory Agent.
# ---------------------------------------------------------------------------
def _load_upstream_inventory_agent() -> tuple[Any, Any]:
    """Import the upstream ``InventoryAgent`` class and ``create_features``.

    Returns ``(InventoryAgentClass, create_features_or_None)`` and raises
    whatever the import fails with (missing project files, missing
    dependency such as torch/sklearn, ...) so the caller can record the
    error and fall back to the stub.

    Two strategies, in order:

    1. Canonical package import -- ``from src.inventory_agent import
       InventoryAgent`` with the inventory project root on ``sys.path``.
       This is exactly how the upstream project's own tests import it,
       and its internal ``from src.features / src.inventory_optimizer /
       src.deep_multitask_agent`` imports resolve the same way.
    2. Load ``src/inventory_agent.py`` by file path under a unique module
       name. This avoids any clash between the upstream top-level module
       name ``inventory_agent`` and this wrapper module
       (``agents.inventory_agent``) on ``sys.path``, while still putting
       both the project root and ``src/`` on ``sys.path`` so the upstream
       module's own relative/fallback imports work.
    """
    # Remove conflicting src directories from sys.path to avoid
    # importing wrong features/cost_optimizer modules.
    for p in list(sys.path):
        normalized = p.replace("\\", "/")
        if "src/procurement" in normalized:
            sys.path.remove(p)
    # Clear cached features module so it re-imports from inventory src
    if "features" in sys.modules:
        del sys.modules["features"]
    for path in (str(_INVENTORY_PROJECT_ROOT), str(_INVENTORY_SRC_DIR)):
        if path in sys.path:
            sys.path.remove(path)
        sys.path.insert(0, path)

    # Strategy 1: canonical `src.inventory_agent` package import.
    try:
        from src.inventory_agent import InventoryAgent as _UpstreamInventoryAgent

        create_features = None
        try:
            from src.features import create_features as _create_features

            create_features = _create_features
        except Exception:  # noqa: BLE001 - features are optional for this wrapper
            create_features = None
        return _UpstreamInventoryAgent, create_features
    except Exception:
        pass  # fall through to the by-path load below

    # Strategy 2: import by file path under a private module name.
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "_upstream_inventory_agent", _INVENTORY_SRC_DIR / "inventory_agent.py"
    )
    if spec is None or spec.loader is None:
        raise ImportError(
            f"could not build import spec for upstream inventory agent at {_INVENTORY_SRC_DIR}"
        )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # raises ImportError if deps/files missing

    create_features = None
    try:
        from src.features import create_features as _create_features

        create_features = _create_features
    except Exception:  # noqa: BLE001
        try:
            from features import create_features as _create_features  # type: ignore[import-not-found]

            create_features = _create_features
        except Exception:  # noqa: BLE001
            create_features = None
    return module.InventoryAgent, create_features


# ---------------------------------------------------------------------------
# The wrapper itself.
# ---------------------------------------------------------------------------
class InventoryAgent(BaseAgent):
    """Wrap the standalone Inventory Agent in the shared BaseAgent contract.

    Args:
        agent_id: id stamped on every proposal (default ``"inventory_agent"``).
        model_path: optional path to the upstream model bundle -- either
            the directory containing ``inventory_agent_models.joblib``
            (the upstream ``InventoryAgent.load()`` convention) or the
            ``.joblib`` file itself. A ``.pth``/``.pt`` path is treated
            as a deep-multitask checkpoint. ``None`` (default) uses the
            inventory project's default bundle location
            (``4th_year_project_Inventory_Agent/models/inventory_agent``)
            when it exists. Nothing is loaded at construction time.
        backend: upstream prediction backend, ``"histgb"`` (default) or
            ``"deep_multitask"``.
    """

    def __init__(
        self,
        agent_id: str = "inventory_agent",
        model_path: str | None = None,
        backend: str = "histgb",
        auto_retrain_config: AutoRetrainConfig | None = None,
    ) -> None:
        super().__init__(
            agent_id=agent_id,
            config={"model_path": model_path, "backend": backend},
        )
        self.model_path = model_path
        self.backend = backend or "histgb"

        # Auto-retrain configuration and state
        self.auto_retrain_config = auto_retrain_config or AutoRetrainConfig()
        self._last_retrain_date: datetime | None = None
        self._samples_since_retrain: int = 0
        self._drift_events_since_retrain: int = 0

        # Raw data buffer for retraining (stores raw rows per SKU)
        self._raw_data_buffer: dict[str, list[dict]] = {}

        # Lazy upstream state: _agent stays None until the first
        # analyze() (see _ensure_agent). _use_stub flips True when the
        # real agent (or the model bundle) could not be loaded, or when
        # an analyze-time failure forced the stub retry.
        self._agent: Any = None
        self._create_features: Any = None
        self._agent_load_attempted = False
        self._use_stub = False
        self._load_error: str | None = None
        self._deep_checkpoint: str | None = None

        # Fields pulled out of sim_state during observe().
        self._date: Any = None
        self._sku_id: Any = None
        self._warehouse_id: Any = None
        self._features: Any = None
        self._feature_df: Any = None  # alias mirroring sibling agents' naming

        # Latest analysis: raw upstream result dict (or stub/placeholder
        # equivalent) plus its most-used sub-structures, cached so
        # propose() never has to re-derive them.
        self._analyzed = False
        self._analysis_error: str | None = None
        self._proposal_raw: dict[str, Any] | None = None
        self._risk_predictions: list[dict[str, Any]] = []
        self._milp_plan: dict[str, Any] | None = None

    # ------------------------------------------------------------------
    # Lazy upstream loading
    # ------------------------------------------------------------------
    def _resolve_model_dir(self) -> str | None:
        """Directory to hand to upstream ``load()``, or None if no bundle applies.

        An explicit ``model_path`` wins: a ``.joblib`` file resolves to
        its parent directory, a ``.pth``/``.pt`` file is remembered as
        the deep checkpoint and yields no joblib dir. With no explicit
        path, the inventory project's default bundle directory is used
        when its bundle file actually exists.
        """
        if self.model_path:
            resolved = _resolve_existing_path(self.model_path)
            if resolved.suffix in (".pth", ".pt"):
                self._deep_checkpoint = str(resolved)
                return None
            if resolved.suffix == ".joblib" or resolved.is_file():
                return str(resolved.parent)
            return str(resolved)

        if (_DEFAULT_MODEL_DIR / _MODEL_BUNDLE_FILENAME).exists():
            return str(_DEFAULT_MODEL_DIR)
        return None

    def _ensure_agent(self) -> Any:
        """Return the upstream agent, loading it (and its model) on first use.

        Any failure -- upstream import, model-bundle load, deep-checkpoint
        attach problems are non-fatal -- degrades to the stub with the
        reason recorded in ``_load_error``. Runs at most once per
        instance; a failed real-agent analyze() swaps in the stub
        explicitly (see analyze()), so this is not retried implicitly.
        """
        if self._agent_load_attempted and self._agent is not None:
            return self._agent
        self._agent_load_attempted = True

        try:
            upstream_class, create_features = _load_upstream_inventory_agent()
            self._create_features = create_features

            agent = upstream_class(agent_id=self.agent_id)

            # Load the saved sklearn quantile/classifier bundle when one
            # is configured/available. A load failure here (missing file,
            # unpickling broken by a different sklearn version, ...) is
            # fatal for the real agent, so it falls through to the stub.
            model_dir = self._resolve_model_dir()
            if model_dir is not None:
                agent.load(model_dir)

            # Deep-multitask backend: attach PyTorch weights when asked
            # for. Failures are not fatal here -- predict would fail and
            # analyze()'s stub retry records the reason. An untrained
            # histgb agent with backend="deep_multitask" likewise fails
            # predict and falls back, which is the honest outcome.
            if self.backend == "deep_multitask":
                checkpoint = self._deep_checkpoint
                if checkpoint is None and _DEFAULT_DEEP_CHECKPOINT.exists():
                    checkpoint = str(_DEFAULT_DEEP_CHECKPOINT)
                if checkpoint is not None:
                    try:
                        agent.attach_deep_predictor(checkpoint)
                    except Exception:  # noqa: BLE001 - recorded via analyze fallback
                        pass

            self._agent = agent
            self._use_stub = False
            return self._agent
        except Exception as exc:  # noqa: BLE001 - any failure -> stub
            self._load_error = f"{type(exc).__name__}: {exc}"
            self._agent = _StubInventoryAgent(agent_id=self.agent_id)
            self._use_stub = True
            return self._agent

    # ------------------------------------------------------------------
    # Contract step 1: observe
    # ------------------------------------------------------------------
    def observe(self, sim_state: dict) -> None:
        """Store the latest simulation state for this agent to work on.

        Expected ``sim_state`` keys::

            date, sku_id, warehouse_id (optional), features (DataFrame)

        See the module docstring for the accepted ``features`` aliases.
        ``date``/``sku_id`` may be omitted when the features frame has
        ``date``/``sku_id`` columns (analyze() derives them from the
        first row). A bare DataFrame passed as ``sim_state`` is also
        accepted and treated as the features frame.

        Observing a new state resets any previous analysis, so a stale
        proposal from an earlier step can never leak into this one.
        """
        super().observe(sim_state)

        # Reset analysis results for the new step.
        self._analyzed = False
        self._analysis_error = None
        self._proposal_raw = None
        self._risk_predictions = []
        self._milp_plan = None

        self._date = None
        self._sku_id = None
        self._warehouse_id = None
        self._features = None
        self._feature_df = None

        if _is_frame(sim_state):
            # Bare-DataFrame convenience form: sim_state IS the features.
            self._features = sim_state
            self._feature_df = sim_state
            self._date = _first_row_value(sim_state, "date")
            self._sku_id = _first_row_value(sim_state, "sku_id")
            self._warehouse_id = _first_row_value(sim_state, "warehouse_id")
            return

        if not isinstance(sim_state, dict):
            return

        self._date = sim_state.get("date")
        self._sku_id = sim_state.get("sku_id")
        self._warehouse_id = sim_state.get("warehouse_id")

        for key in _FEATURES_FRAME_KEYS:
            if sim_state.get(key) is not None:
                self._features = sim_state.get(key)
                break
        self._feature_df = self._features

    # ------------------------------------------------------------------
    # Feature-frame preparation
    # ------------------------------------------------------------------
    def _prepare_feature_frame(self, frame: Any, agent: Any) -> Any:
        """Return a frame the upstream agent can predict on.

        Pass-through when the frame already carries every column in the
        trained model's ``feature_cols`` (the normal case: caller
        supplies the 55-column engineered frame). For a raw frame (the
        columns ``create_features`` needs), apply upstream
        ``create_features`` when it is available and yields rows;
        ``create_features`` drops lag-warmup rows, so a too-short slice
        comes back empty and we fall through to the original frame --
        the stub (and the real agent's own error handling in analyze())
        then deal with it honestly instead of silently predicting on
        nothing.
        """
        if not _is_frame(frame):
            return frame

        columns = set(frame.columns)
        feature_cols = list(getattr(agent, "feature_cols", []) or [])
        if feature_cols and set(feature_cols).issubset(columns):
            return frame

        if self._create_features is not None and _RAW_REQUIRED_COLUMNS.issubset(columns):
            try:
                engineered = self._create_features(frame)
            except Exception:  # noqa: BLE001 - fall through to raw frame / stub path
                engineered = None
            if engineered is not None and _is_frame(engineered) and len(engineered) > 0:
                return engineered

        return frame

    def _analyze_without_date_sku(self, agent: Any, df_feat: Any) -> dict[str, Any]:
        """Predict + optimize when no date/SKU is known for a full proposal call.

        This is the fallback companion to
        ``generate_inventory_proposal`` (which needs a concrete
        date+SKU): call ``predict_batch_risk`` for regime/safety-stock
        predictions and, when the frame also carries the MILP state
        columns and the agent exposes an optimizer, solve
        ``optimize_replenishment`` with the same per-warehouse state
        dicts the upstream proposal builder constructs.
        """
        preds = agent.predict_batch_risk(df_feat, backend=self.backend)

        milp_plan: dict[str, Any] = {
            "status": "NOT_OPTIMIZED",
            "total_cost_usd": 0.0,
            "total_reorder_qty": 0.0,
            "warehouse_plans": [],
            "transshipments": [],
        }

        optimizer = getattr(agent, "optimizer", None)
        if optimizer is not None and _is_frame(df_feat) and set(_OPTIMIZER_STATE_COLUMNS).issubset(
            set(df_feat.columns)
        ):
            warehouse_states: list[dict[str, Any]] = []
            seen: set[str] = set()
            for (_, row), pred in zip(df_feat.iterrows(), preds):
                warehouse_id = str(
                    _row_value(row, "warehouse_id", self._warehouse_id or "WH_Central")
                )
                if warehouse_id in seen:
                    continue  # optimizer requires unique warehouse ids; keep first
                seen.add(warehouse_id)
                warehouse_states.append(
                    {
                        "warehouse_id": warehouse_id,
                        "current_inventory": _safe_float(_row_value(row, "ending_inventory")),
                        "in_transit_inventory": _safe_float(
                            _row_value(row, "in_transit_inventory")
                        ),
                        "daily_demand": _safe_float(_row_value(row, "daily_demand")),
                        "capacity": _safe_float(_row_value(row, "warehouse_capacity")),
                        "unit_holding_cost": _safe_float(_row_value(row, "unit_holding_cost")),
                        "stockout_penalty_cost": _safe_float(
                            _row_value(row, "stockout_penalty_cost")
                        ),
                        "ordering_cost": _safe_float(_row_value(row, "ordering_cost")),
                        "lead_time_days": _safe_float(_row_value(row, "lead_time_days")),
                        "predicted_ss_p50": _safe_float(pred.get("predicted_ss_p50")),
                        "predicted_ss_p90": _safe_float(pred.get("predicted_ss_p90")),
                        "prob_critical_stockout": _safe_float(
                            pred.get("prob_critical_stockout")
                        ),
                    }
                )
            if warehouse_states:
                milp_plan = optimizer.optimize_replenishment(warehouse_states)

        risk_cards: list[dict[str, Any]] = []
        if _is_frame(df_feat):
            for (_, row), pred in zip(df_feat.iterrows(), preds):
                card = dict(pred)
                card.setdefault(
                    "warehouse_id", _row_value(row, "warehouse_id", self._warehouse_id)
                )
                risk_cards.append(card)
        else:
            risk_cards = list(preds)

        return {
            "agent_id": self.agent_id,
            "date": str(self._date) if self._date is not None else None,
            "sku_id": self._sku_id,
            "backend": self.backend,
            "warehouse_risk_predictions": risk_cards,
            "milp_optimal_plan": milp_plan,
            "procurement_order_request_qty": _safe_float(milp_plan.get("total_reorder_qty")),
            "_partial": True,
        }

    def _placeholder_result(self) -> dict[str, Any]:
        """Zeroed result in upstream shape, for when there is nothing to predict on."""
        card = {
            "warehouse_id": self._warehouse_id,
            "predicted_regime_id": 0,
            "predicted_regime_label": "Healthy",
            "prob_healthy": 1.0,
            "prob_low_stock": 0.0,
            "prob_critical_stockout": 0.0,
            "predicted_ss_p10": 0.0,
            "predicted_ss_p50": 0.0,
            "predicted_ss_p90": 0.0,
            "uncertainty_band_units": 0.0,
        }
        plan = {
            "status": "STUB",
            "total_cost_usd": 0.0,
            "total_reorder_qty": 0.0,
            "warehouse_plans": [
                {"warehouse_id": self._warehouse_id, "reorder_qty": 0.0}
            ]
            if self._warehouse_id is not None
            else [],
            "transshipments": [],
        }
        return {
            "agent_id": self.agent_id,
            "date": str(self._date) if self._date is not None else None,
            "sku_id": self._sku_id,
            "backend": self.backend,
            "warehouse_risk_predictions": [card],
            "milp_optimal_plan": plan,
            "procurement_order_request_qty": 0.0,
            "_stub": True,
        }

    def _store_result(self, result: dict[str, Any]) -> None:
        """Cache an upstream/stub result and its key sub-structures."""
        self._proposal_raw = result
        self._risk_predictions = list(result.get("warehouse_risk_predictions") or [])
        self._milp_plan = result.get("milp_optimal_plan") or {}

        # Adopt date/sku from the result when observe() did not supply
        # them (e.g. derived from the features frame in analyze()).
        if self._date is None and result.get("date") is not None:
            self._date = result.get("date")
        if self._sku_id is None and result.get("sku_id") is not None:
            self._sku_id = result.get("sku_id")

    # ------------------------------------------------------------------
    # Contract step 2: analyze
    # ------------------------------------------------------------------
    def analyze(self) -> None:
        """Run prediction + MILP optimization on the observed state.

        Primary path: the upstream
        ``generate_inventory_proposal(df_feat, date, sku_id, backend)``,
        which internally calls ``predict_batch_risk`` (3-class regime +
        P10/P50/P90 safety stock for every warehouse) and then
        ``optimizer.optimize_replenishment`` (multi-warehouse MILP with
        lateral transshipments). When no date/SKU can be determined,
        :meth:`_analyze_without_date_sku` calls predict + optimize
        directly.

        Any failure (no features frame, untrained agent, missing
        columns, MILP infeasible, ...) is recorded in
        ``_analysis_error`` and retried once through the stub on the
        original frame; if even that fails, a zeroed placeholder result
        is stored. analyze() therefore never raises for data/dependency
        problems -- propose() reports them via payload/confidence.
        """
        self._analyzed = True
        self._analysis_error = None
        self._proposal_raw = None
        self._risk_predictions = []
        self._milp_plan = None

        if self._features is None:
            self._analysis_error = (
                "observe() received no features DataFrame (expected sim_state['features'])"
            )
            self._store_result(self._placeholder_result())
            return

        agent = self._ensure_agent()
        frame = _as_frame(self._features)

        try:
            df_feat = self._prepare_feature_frame(frame, agent)

            # Date/SKU: explicit sim_state wins; otherwise derive from
            # the (possibly feature-engineered) frame's first row.
            date = self._date or _first_row_value(df_feat, "date") or _first_row_value(frame, "date")
            sku_id = (
                self._sku_id
                or _first_row_value(df_feat, "sku_id")
                or _first_row_value(frame, "sku_id")
            )
            if date is not None:
                self._date = date
            if sku_id is not None:
                self._sku_id = sku_id

            if date is not None and sku_id is not None:
                result = agent.generate_inventory_proposal(
                    df_feat, str(date), str(sku_id), backend=self.backend
                )
            else:
                result = self._analyze_without_date_sku(agent, df_feat)

            self._store_result(result)
            return
        except Exception as exc:  # noqa: BLE001 - degrade to stub, report via propose()
            self._analysis_error = f"{type(exc).__name__}: {exc}"

        # Stub retry on the original (un-engineered) frame: the stub
        # needs no feature columns, so raw frames still yield per-
        # warehouse placeholder plans instead of an empty proposal.
        stub = _StubInventoryAgent(agent_id=self.agent_id)
        self._agent = stub
        self._use_stub = True
        try:
            result = stub.generate_inventory_proposal(
                frame,
                str(self._date) if self._date is not None else None,
                self._sku_id,
                backend=self.backend,
            )
        except Exception:  # noqa: BLE001 - last resort: manual placeholder
            result = self._placeholder_result()
        self._store_result(result)

    # ------------------------------------------------------------------
    # Contract step 3: propose
    # ------------------------------------------------------------------
    @staticmethod
    def _find_for_warehouse(items: list[dict[str, Any]], warehouse_id: Any) -> dict[str, Any] | None:
        """First dict in ``items`` whose warehouse_id matches (string-insensitive)."""
        if warehouse_id is None:
            return None
        for item in items:
            if item is None:
                continue
            if str(item.get("warehouse_id")) == str(warehouse_id):
                return item
        return None

    def propose(self) -> dict:
        """Build an ``inventory_replenishment`` proposal from the last analysis.

        Payload (singular fields describe the requested warehouse, or
        the highest-risk warehouse when none was requested -- see the
        module docstring)::

            {
              "warehouse_id": ..., "sku_id": ...,
              "reorder_qty": ...,                      # that warehouse's MILP qty
              "safety_stock_p10": ..., "safety_stock_p50": ...,
              "safety_stock_p90": ...,
              "regime": ...,                           # e.g. "Critical Stockout"
              "transshipments": [...],                 # network-wide MILP moves
              "procurement_order_request_qty": ...,    # network total reorder qty
              # extras: date, backend, warehouse_plans,
              #         warehouse_risk_predictions, total_reorder_qty,
              #         source, and analysis_error/load_error when present
            }

        Confidence is the chosen card's max regime probability for a
        real (trained, loaded) analysis, and 0.0 for stub/error results.
        Priority maps the regime: Critical -> "critical", Low Stock ->
        "high", Healthy with a reorder -> "normal", otherwise "low"
        (always "low" for stub/error results).
        """
        # Standalone propose() (no explicit analyze() call) still works:
        # run the analysis for the currently observed state first.
        if not self._analyzed:
            self.analyze()

        raw = self._proposal_raw or {}
        milp_plan = self._milp_plan or raw.get("milp_optimal_plan") or {}
        warehouse_plans: list[dict[str, Any]] = list(milp_plan.get("warehouse_plans") or [])
        risk_cards: list[dict[str, Any]] = list(
            raw.get("warehouse_risk_predictions") or self._risk_predictions or []
        )

        # --- pick the representative warehouse card + plan --------------
        card: dict[str, Any] | None = None
        if self._warehouse_id is not None:
            card = self._find_for_warehouse(risk_cards, self._warehouse_id)
        if card is None and risk_cards:
            # No warehouse requested (or it was not in the results):
            # the highest-risk warehouse is the decision-relevant one.
            card = max(
                risk_cards,
                key=lambda c: _safe_float(c.get("prob_critical_stockout")),
            )

        representative_warehouse = (
            (card or {}).get("warehouse_id")
            if card is not None
            else self._warehouse_id
        )
        plan = self._find_for_warehouse(warehouse_plans, representative_warehouse)
        if plan is None and warehouse_plans:
            plan = warehouse_plans[0]

        if plan is not None and "reorder_qty" in plan:
            reorder_qty = _safe_float(plan.get("reorder_qty"))
        else:
            # No per-warehouse plan: fall back to the network total so
            # the singular field is never worse than silently zero when
            # the optimizer did order something.
            reorder_qty = _safe_float(milp_plan.get("total_reorder_qty"))

        procurement_qty = _safe_float(
            raw.get("procurement_order_request_qty", milp_plan.get("total_reorder_qty")),
            default=reorder_qty,
        )

        card = card or {}
        regime = card.get("predicted_regime_label") or card.get("regime") or "Healthy"
        prob_critical = _safe_float(card.get("prob_critical_stockout"))

        is_stub_result = bool(self._use_stub or raw.get("_stub"))
        has_error = bool(self._analysis_error)

        # --- confidence / priority --------------------------------------
        if is_stub_result or has_error:
            confidence = 0.0
            priority = "low"
        else:
            regime_probs = [
                _safe_float(card.get(key))
                for key in ("prob_healthy", "prob_low_stock", "prob_critical_stockout")
                if key in card
            ]
            confidence = max(regime_probs) if regime_probs else 0.85
            confidence = min(max(confidence, 0.0), 1.0)

            regime_label = str(regime).lower()
            if "critical" in regime_label or prob_critical >= 0.5:
                priority = "critical"
            elif "low" in regime_label or prob_critical >= 0.25:
                priority = "high"
            elif reorder_qty > 0:
                priority = "normal"
            else:
                priority = "low"

        payload: dict[str, Any] = {
            "warehouse_id": representative_warehouse,
            "sku_id": self._sku_id if self._sku_id is not None else raw.get("sku_id"),
            "reorder_qty": round(reorder_qty, 2),
            "safety_stock_p10": round(_safe_float(card.get("predicted_ss_p10")), 2),
            "safety_stock_p50": round(_safe_float(card.get("predicted_ss_p50")), 2),
            "safety_stock_p90": round(_safe_float(card.get("predicted_ss_p90")), 2),
            "regime": regime,
            "transshipments": milp_plan.get("transshipments") or [],
            "procurement_order_request_qty": round(procurement_qty, 2),
            # Extras (payload is agent-specific by design): context the
            # coordinator needs to act without opening the raw result.
            "date": str(self._date) if self._date is not None else raw.get("date"),
            "backend": self.backend,
            "total_reorder_qty": round(_safe_float(milp_plan.get("total_reorder_qty")), 2),
            "warehouse_plans": warehouse_plans,
            "warehouse_risk_predictions": risk_cards,
            "source": "stub" if (is_stub_result or has_error) else "upstream_inventory_agent",
        }
        if has_error:
            payload["analysis_error"] = self._analysis_error
        if self._load_error:
            payload["load_error"] = self._load_error

        return self.build_proposal(
            proposal_type="inventory_replenishment",
            payload=payload,
            sku_id=payload["sku_id"],
            confidence=round(float(confidence), 4),
            priority=priority,
        )

    # ------------------------------------------------------------------
    # Convenience accessors (mirrors sibling wrappers)
    # ------------------------------------------------------------------
    @property
    def use_stub(self) -> bool:
        """True when the latest loading/analysis fell back to the stub agent."""
        return bool(self._use_stub)

    @property
    def load_error(self) -> str | None:
        """Why the real upstream agent/model could not be loaded, if so."""
        return self._load_error

    @property
    def analysis_error(self) -> str | None:
        """Why the last analyze() fell back (or None on a clean real run)."""
        return self._analysis_error

    @property
    def last_analysis(self) -> dict[str, Any] | None:
        """Raw upstream result dict from the last analyze() (or stub equivalent)."""
        return self._proposal_raw

    # Backwards-friendly alias matching the upstream/procurement naming.
    last_proposal = last_analysis

    def run_day(self, sim_state: dict | None = None) -> dict:
        """One-shot observe -> analyze -> propose, returning the proposal dict.

        With ``sim_state=None`` the currently observed state is reused
        (observe() is skipped), which is handy after a manual observe().
        """
        if sim_state is not None:
            self.observe(sim_state)
        self.analyze()
        return self.propose()

    # ------------------------------------------------------------------
    # Auto-Retrain on Drift
    # ------------------------------------------------------------------
    def maybe_auto_retrain(
        self,
        drift_result: dict[str, Any],
        sim_state: dict[str, Any],
        df_feat_full: Any,
    ) -> dict[str, Any] | None:
        """Automatically retrain the upstream InventoryAgent when significant drift is detected.

        This method is called after `check_concept_drift` returns `drift_detected=True`.
        It enforces a cooldown period and minimum sample requirements before triggering
        a retrain on a recent data window.

        Args:
            drift_result: Dict returned by `upstream_agent.check_concept_drift()` containing
                keys: "stream_key", "drift_detected", "mean_prev_error", "mean_curr_error",
                "hoeffding_threshold".
            sim_state: Current simulation state dict (must contain "date", "sku_id").
            df_feat_full: Full engineered feature DataFrame spanning the simulation history.
                Must have "date", "sku_id", "warehouse_id" columns and the model's feature_cols.

        Returns:
            Dict with retrain event details if retrain was triggered, None otherwise.
            Retrain event dict contains:
                - "retrain_triggered": True
                - "retrain_date": ISO date string
                - "stream_key": drift stream identifier
                - "metrics_before": dict of evaluation metrics before retrain
                - "metrics_after": dict of evaluation metrics after retrain
                - "train_samples": number of training samples used
                - "test_samples": number of test samples used
                - "window_days": size of retrain window in days
        """
        # Only act on confirmed drift
        if not drift_result.get("drift_detected", False):
            return None

        # Track drift events
        self._drift_events_since_retrain += 1

        # Check cooldown
        current_date = sim_state.get("date")
        if current_date is None:
            current_date = sim_state.get("target_date")
        if isinstance(current_date, str):
            try:
                current_dt = datetime.fromisoformat(current_date[:10])
            except Exception:
                current_dt = datetime.now()
        elif isinstance(current_date, datetime):
            current_dt = current_date
        else:
            current_dt = datetime.now()

        cooldown_days = self.auto_retrain_config.retrain_cooldown_days
        if self._last_retrain_date is not None:
            days_since_retrain = (current_dt - self._last_retrain_date).days
            if days_since_retrain < cooldown_days:
                return {
                    "retrain_triggered": False,
                    "reason": f"cooldown_active",
                    "days_since_last_retrain": days_since_retrain,
                    "cooldown_days": cooldown_days,
                }

        # Check minimum samples since last retrain
        min_samples = self.auto_retrain_config.min_samples_for_retrain
        if self._samples_since_retrain < min_samples:
            return {
                "retrain_triggered": False,
                "reason": "insufficient_samples",
                "samples_since_retrain": self._samples_since_retrain,
                "min_samples_required": min_samples,
            }

        # Check drift significance with multiplier
        threshold = drift_result.get("hoeffding_threshold", 0.0)
        mean_prev = drift_result.get("mean_prev_error", 0.0)
        mean_curr = drift_result.get("mean_curr_error", 0.0)
        multiplier = self.auto_retrain_config.drift_threshold_multiplier
        if mean_curr - mean_prev < multiplier * threshold:
            return {
                "retrain_triggered": False,
                "reason": "drift_below_threshold",
                "mean_curr_error": mean_curr,
                "mean_prev_error": mean_prev,
                "threshold": threshold,
                "multiplier": multiplier,
            }

        # --- Trigger retrain ---
        sku_id = sim_state.get("sku_id")
        if sku_id is None:
            return {"retrain_triggered": False, "reason": "no_sku_id_in_sim_state"}

        # Ensure upstream agent is loaded
        upstream_agent = self._ensure_agent()
        if upstream_agent is None or self._use_stub:
            return {"retrain_triggered": False, "reason": "upstream_agent_unavailable"}

        # Capture metrics before retrain (run backtest on recent window)
        metrics_before = {}
        try:
            test_days = self.auto_retrain_config.test_days
            backtest = upstream_agent.run_rolling_backtest(df_feat_full, test_days=test_days)
            metrics_before = {
                "regime_accuracy": backtest.get("regime_accuracy"),
                "regime_macro_f1": backtest.get("regime_macro_f1"),
                "safety_stock_mae": backtest.get("safety_stock_mae"),
                "coverage_80pct": backtest.get("coverage_80pct"),
                "drift_alerts_count": backtest.get("drift_alerts_count"),
            }
        except Exception as exc:
            metrics_before = {"error": f"pre_retrain_backtest_failed: {exc}"}

        # Determine retrain window: last 2 * test_days days of data
        window_days = self.auto_retrain_config.test_days * 2
        try:
            # Use raw data buffer instead of engineered features
            # The upstream train() expects raw data format (columns for create_features)
            raw_buffer = self._raw_data_buffer.get(sku_id, [])
            if not raw_buffer:
                return {
                    "retrain_triggered": False,
                    "reason": "no_raw_data_in_buffer",
                    "sku_id": sku_id,
                }

            # Convert to DataFrame and filter to window
            df_raw = pd.DataFrame(raw_buffer)
            if "date" in df_raw.columns:
                df_raw["date"] = pd.to_datetime(df_raw["date"])
                cutoff_date = df_raw["date"].max() - timedelta(days=window_days)
                df_raw = df_raw[df_raw["date"] >= cutoff_date]

            if len(df_raw) < min_samples:
                return {
                    "retrain_triggered": False,
                    "reason": "insufficient_data_in_window",
                    "window_samples": len(df_raw),
                    "window_days": window_days,
                    "min_samples": min_samples,
                }

            # Retrain using upstream agent's train method on raw data
            import tempfile
            import os
            with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as tmp:
                tmp_path = tmp.name
                df_raw.to_csv(tmp_path, index=False)

            try:
                eval_summary = upstream_agent.train(tmp_path, test_days=self.auto_retrain_config.test_days)
            finally:
                try:
                    os.unlink(tmp_path)
                except Exception:
                    pass

            # Save updated model bundle
            model_dir = self._resolve_model_dir()
            if model_dir is not None:
                upstream_agent.save(model_dir)

            # Capture metrics after retrain
            metrics_after = {}
            try:
                # Need full raw data for backtest
                full_raw = pd.DataFrame(self._raw_data_buffer.get(sku_id, []))
                if "date" in full_raw.columns:
                    full_raw["date"] = pd.to_datetime(full_raw["date"])
                backtest_after = upstream_agent.run_rolling_backtest(full_raw, test_days=self.auto_retrain_config.test_days)
                metrics_after = {
                    "regime_accuracy": backtest_after.get("regime_accuracy"),
                    "regime_macro_f1": backtest_after.get("regime_macro_f1"),
                    "safety_stock_mae": backtest_after.get("safety_stock_mae"),
                    "coverage_80pct": backtest_after.get("coverage_80pct"),
                    "drift_alerts_count": backtest_after.get("drift_alerts_count"),
                }
            except Exception as exc:
                metrics_after = {"error": f"post_retrain_backtest_failed: {exc}"}

            # Update state
            self._last_retrain_date = current_dt
            self._samples_since_retrain = 0
            self._drift_events_since_retrain = 0

            retrain_event = {
                "retrain_triggered": True,
                "retrain_date": current_dt.date().isoformat(),
                "retrain_timestamp": current_dt.isoformat(),
                "stream_key": drift_result.get("stream_key"),
                "sku_id": sku_id,
                "window_days": window_days,
                "train_samples": eval_summary.get("train_samples"),
                "test_samples": eval_summary.get("test_samples"),
                "metrics_before": metrics_before,
                "metrics_after": metrics_after,
                "eval_summary": eval_summary,
            }

            # Log the retrain event
            print(
                f"[{self.agent_id}] AUTO-RETRAIN triggered for {sku_id} "
                f"(stream: {drift_result.get('stream_key')}) on {current_dt.date()}. "
                f"Train samples: {eval_summary.get('train_samples')}, "
                f"Test Acc: {eval_summary.get('test_regime_accuracy'):.4f} -> "
                f"{metrics_after.get('regime_accuracy', 'N/A')}"
            )

            return retrain_event

        except Exception as exc:
            return {
                "retrain_triggered": False,
                "reason": f"retrain_failed: {type(exc).__name__}: {exc}",
            }

    def record_sample_for_retrain(self, raw_row: dict[str, Any]) -> None:
        """Record a raw data row for potential future retraining.

        Args:
            raw_row: Dictionary with raw columns (date, warehouse_id, sku_id,
                ending_inventory, daily_demand, target_safety_stock, is_stockout_risk, etc.)
        """
        sku_id = raw_row.get("sku_id")
        if sku_id is None:
            return
        self._raw_data_buffer.setdefault(sku_id, []).append(raw_row)
        self._samples_since_retrain += 1

    # ------------------------------------------------------------------
    # Convenience accessors (mirrors sibling wrappers)
    # ------------------------------------------------------------------
    @property
    def use_stub(self) -> bool:
        """True when the latest loading/analysis fell back to the stub agent."""
        return bool(self._use_stub)

    @property
    def load_error(self) -> str | None:
        """Why the real upstream agent/model could not be loaded, if so."""
        return self._load_error

    @property
    def analysis_error(self) -> str | None:
        """Why the last analyze() fell back (or None on a clean real run)."""
        return self._analysis_error

    @property
    def last_analysis(self) -> dict[str, Any] | None:
        """Raw upstream result dict from the last analyze() (or stub equivalent)."""
        return self._proposal_raw

    # Backwards-friendly alias matching the upstream/procurement naming.
    last_proposal = last_analysis

    def run_day(self, sim_state: dict | None = None) -> dict:
        """One-shot observe -> analyze -> propose, returning the proposal dict.

        With ``sim_state=None`` the currently observed state is reused
        (observe() is skipped), which is handy after a manual observe().
        """
        if sim_state is not None:
            self.observe(sim_state)
        self.analyze()
        return self.propose()

