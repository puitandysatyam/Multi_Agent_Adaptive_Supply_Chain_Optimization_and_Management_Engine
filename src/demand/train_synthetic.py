"""Train Demand Agent on synthetic supply-chain data (SKU_01/02/03)."""

import os
import numpy as np
import pandas as pd
import joblib
from lightgbm import LGBMRegressor

DATA_DIR = "data/supply_chain"
PROC_DIR = "data/processed"
MODEL_DIR = "models"
FEATURE_COLS = ["lag_1", "lag_7", "lag_14", "roll_mean_7", "roll_std_7",
                "roll_mean_14", "roll_std_14", "dow_sin", "dow_cos", "regime_z"]
QUANTILES = (0.1, 0.5, 0.9)

os.makedirs(PROC_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# 1. Build daily_sku.csv from synthetic demand
demand = pd.read_csv(os.path.join(DATA_DIR, "demand.csv"))
demand["date"] = pd.to_datetime(demand["date"])
daily = demand.groupby(["date", "sku_id"], as_index=False).agg(
    Quantity=("qty_sold", "sum"), AvgUnitPrice=("unit_price", "mean"))
daily = daily.rename(columns={"date": "InvoiceDate", "sku_id": "StockCode"})

full_dates = pd.date_range(daily["InvoiceDate"].min(), daily["InvoiceDate"].max(), freq="D")
skus = daily["StockCode"].unique()
full_idx = pd.MultiIndex.from_product([skus, full_dates], names=["StockCode", "InvoiceDate"])
daily = daily.set_index(["StockCode", "InvoiceDate"]).reindex(full_idx).reset_index()
daily["Quantity"] = daily["Quantity"].fillna(0)
daily["AvgUnitPrice"] = daily.groupby("StockCode")["AvgUnitPrice"].ffill().bfill()
daily.to_csv(os.path.join(PROC_DIR, "daily_sku.csv"), index=False)
print("daily_sku:", daily.shape)

# 2. Features
df = daily.copy()
df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
df = df.sort_values(["StockCode", "InvoiceDate"]).reset_index(drop=True)
g = df.groupby("StockCode", group_keys=False)
dow = df["InvoiceDate"].dt.dayofweek
df["dow_sin"] = np.sin(2 * np.pi * dow / 7.0)
df["dow_cos"] = np.cos(2 * np.pi * dow / 7.0)
for k in (1, 7, 14):
    df[f"lag_{k}"] = g["Quantity"].shift(k)
shifted = g["Quantity"].shift(1)
for w in (7, 14):
    df[f"roll_mean_{w}"] = shifted.groupby(df["StockCode"]).transform(lambda s: s.rolling(w, min_periods=1).mean())
    df[f"roll_std_{w}"] = shifted.groupby(df["StockCode"]).transform(lambda s: s.rolling(w, min_periods=1).std())
df["regime_z"] = (df["lag_1"] - df["roll_mean_14"]) / (df["roll_std_14"] + 1e-4)
df = df.dropna(subset=["lag_14"]).reset_index(drop=True)
df.to_csv(os.path.join(PROC_DIR, "features.csv"), index=False)
print("features:", df.shape)

# 3. Train quantile models
for q in QUANTILES:
    m = LGBMRegressor(objective="quantile", alpha=q, n_estimators=200,
                      learning_rate=0.05, num_leaves=31, random_state=42, verbose=-1)
    m.fit(df[FEATURE_COLS], df["Quantity"])
    joblib.dump(m, os.path.join(MODEL_DIR, f"lgbm_q{int(q*100)}.joblib"))
    print(f"trained q={q}")

print("Done. Models saved to", MODEL_DIR)