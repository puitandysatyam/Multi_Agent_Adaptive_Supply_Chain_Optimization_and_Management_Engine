"""
Feature Engineering Pipeline for Procurement Supplier Delay Prediction
and Lead-Time Uncertainty Quantification.

Constructs leakage-free temporal, supplier-history, and exogenous risk features:
- Cyclical calendar encodings (day-of-week & month sin/cos)
- Lagged lead time & delay features (t-1, t-2, t-3, t-7, t-14)
- Shifted rolling statistics (7-day and 14-day mean & std of actual lead time and delay)
- Supplier on-time reliability rolling rate (14-day)
- Delay momentum / Z-score relative to supplier baseline
- Exogenous risk interaction terms (port congestion x utilization, shock x promised LT)
- One-hot encodings for supplier_id and sku_id
"""

import numpy as np
import pandas as pd
from typing import List, Tuple


def create_features(
    df: pd.DataFrame,
    lags: List[int] = [1, 2, 3, 7, 14],
    rolling_windows: List[int] = [7, 14],
) -> pd.DataFrame:
    df_feat = df.copy()
    df_feat["date"] = pd.to_datetime(df_feat["date"])
    df_feat = df_feat.sort_values(by=["supplier_id", "sku_id", "date"]).reset_index(drop=True)

    # 1. Cyclical calendar encodings
    df_feat["dow_sin"] = np.sin(2 * np.pi * df_feat["day_of_week"] / 7.0)
    df_feat["dow_cos"] = np.cos(2 * np.pi * df_feat["day_of_week"] / 7.0)
    df_feat["month_sin"] = np.sin(2 * np.pi * df_feat["month"] / 12.0)
    df_feat["month_cos"] = np.cos(2 * np.pi * df_feat["month"] / 12.0)

    # 2. Group-specific lag & rolling features (shifted by 1 to avoid leakage)
    grp = df_feat.groupby(["supplier_id", "sku_id"])

    for lag in lags:
        df_feat[f"lt_lag_{lag}"] = grp["actual_lead_time"].shift(lag)
        df_feat[f"delay_lag_{lag}"] = grp["delay_days"].shift(lag)

    for w in rolling_windows:
        df_feat[f"lt_roll_mean_{w}"] = grp["actual_lead_time"].transform(
            lambda s: s.shift(1).rolling(window=w).mean()
        )
        df_feat[f"lt_roll_std_{w}"] = grp["actual_lead_time"].transform(
            lambda s: s.shift(1).rolling(window=w).std()
        )
        df_feat[f"delay_roll_mean_{w}"] = grp["delay_days"].transform(
            lambda s: s.shift(1).rolling(window=w).mean()
        )

    # Rolling 14-day empirical on-time rate
    df_feat["ontime_rate_14"] = grp["is_delayed"].transform(
        lambda s: 1.0 - s.shift(1).rolling(window=14).mean()
    )

    # 3. Deviation / Momentum signals
    df_feat["lt_lag1_zscore_14"] = (
        (df_feat["lt_lag_1"] - df_feat["lt_roll_mean_14"]) / (df_feat["lt_roll_std_14"] + 1e-4)
    )
    df_feat["delay_momentum_7_14"] = (
        (df_feat["delay_roll_mean_7"] + 0.05) / (df_feat["delay_roll_mean_14"] + 0.05)
    )

    # 4. Operational & Exogenous Interaction Features
    df_feat["order_capacity_ratio"] = df_feat["order_quantity"] / (df_feat["supplier_capacity"] + 1e-4)
    df_feat["congestion_x_util"] = df_feat["port_congestion_index"] * df_feat["supplier_utilization"]
    df_feat["composite_risk_index"] = (
        0.45 * df_feat["port_congestion_index"]
        + 0.30 * df_feat["weather_risk_index"]
        + 0.25 * df_feat["supply_shock_signal"]
    )
    df_feat["util_overload"] = np.maximum(0.0, df_feat["supplier_utilization"] - 0.80)

    # 5. One-hot encodings for supplier and SKU
    sup_dummies = pd.get_dummies(df_feat["supplier_id"], prefix="sup", dtype=float)
    sku_dummies = pd.get_dummies(df_feat["sku_id"], prefix="sku", dtype=float)
    df_feat = pd.concat([df_feat, sup_dummies, sku_dummies], axis=1)

    df_feat = df_feat.dropna().reset_index(drop=True)
    return df_feat


def get_feature_columns(df_feat: pd.DataFrame) -> List[str]:
    exclude = {
        "date",
        "supplier_id",
        "sku_id",
        "actual_lead_time",
        "delay_days",
        "is_delayed",
        "delay_regime",
    }
    return [c for c in df_feat.columns if c not in exclude]


def prepare_train_test_split(
    df_feat: pd.DataFrame,
    test_days: int = 90,
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    max_date = df_feat["date"].max()
    cutoff_date = max_date - pd.Timedelta(days=test_days)
    train_df = df_feat[df_feat["date"] <= cutoff_date].copy().reset_index(drop=True)
    test_df = df_feat[df_feat["date"] > cutoff_date].copy().reset_index(drop=True)
    feature_cols = get_feature_columns(df_feat)
    return train_df, test_df, feature_cols
