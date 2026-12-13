"""Adapter: canonical supply-chain data -> Procurement Agent input contract."""

import pandas as pd
from adapters.base import select_columns, ensure_columns, fill_defaults

PROCUREMENT_REQUIRED = ["order_id", "supplier_id", "sku_id", "order_date", "qty", "promised_lt", "actual_lt"]


def to_procurement_input(df, mapping=None, defaults=None):
    mapping = mapping or {
        "order_id": "order_id", "supplier_id": "supplier_id", "sku_id": "sku_id",
        "order_date": "order_date", "qty": "qty", "promised_lt": "promised_lt",
        "actual_lt": "actual_lt", "status": "status",
    }
    out = select_columns(df, mapping)
    out = ensure_columns(out, PROCUREMENT_REQUIRED)
    out = fill_defaults(out, defaults or {"status": "delivered"})
    out["order_date"] = pd.to_datetime(out["order_date"])
    return out