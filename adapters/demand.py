"""Adapter: canonical supply-chain data -> Demand Agent input contract.

Canonical Demand Agent input (ADR-003):
  Required: [date, sku_id, store_or_region, quantity_sold, unit_price]
  Optional: [is_promo, discount_pct, external_signal]
"""

import pandas as pd
from adapters.base import select_columns, ensure_columns, fill_defaults

DEMAND_REQUIRED = ["date", "sku_id", "store_or_region", "quantity_sold", "unit_price"]
DEMAND_OPTIONAL = ["is_promo", "discount_pct", "external_signal"]


def to_demand_input(df, mapping=None, defaults=None):
    """
    Convert any tabular source into Demand Agent canonical input.

    mapping: dict {canonical_col: source_col}; defaults for missing optional cols.
    Works with UCI, Olist, or the synthetic supply_chain demand table.
    """
    mapping = mapping or {
        "date": "date",
        "sku_id": "sku_id",
        "store_or_region": "region",
        "quantity_sold": "qty_sold",
        "unit_price": "unit_price",
        "is_promo": "is_promo",
    }
    out = select_columns(df, mapping)
    out = ensure_columns(out, DEMAND_REQUIRED)
    out = fill_defaults(out, defaults or {"is_promo": 0, "discount_pct": 0.0, "external_signal": None})
    out["date"] = pd.to_datetime(out["date"])
    out["quantity_sold"] = pd.to_numeric(out["quantity_sold"], errors="coerce").fillna(0)
    out["unit_price"] = pd.to_numeric(out["unit_price"], errors="coerce")
    return out[DEMAND_REQUIRED + [c for c in DEMAND_OPTIONAL if c in out.columns]]