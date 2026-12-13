"""Adapter: canonical supply-chain data -> Inventory Agent input contract."""

import pandas as pd
from adapters.base import select_columns, ensure_columns, fill_defaults

INVENTORY_REQUIRED = ["date", "warehouse_id", "sku_id", "on_hand"]


def to_inventory_input(df, mapping=None, defaults=None):
    mapping = mapping or {
        "date": "date", "warehouse_id": "warehouse_id", "sku_id": "sku_id",
        "on_hand": "on_hand", "in_transit": "in_transit", "safety_stock": "safety_stock",
    }
    out = select_columns(df, mapping)
    out = ensure_columns(out, INVENTORY_REQUIRED)
    out = fill_defaults(out, defaults or {"in_transit": 0, "safety_stock": 0})
    out["date"] = pd.to_datetime(out["date"])
    return out