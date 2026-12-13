"""
Leakage-Free Feature Engineering Pipeline for Inventory Stockout Risk Detection
and Probabilistic Safety Stock Forecasting.

Constructs strictly pre-demand temporal, warehouse-history, and exogenous risk features:
- Cyclical calendar encodings (day-of-week & month sin/cos)
- Lagged ending inventory, daily demand, and safety stock (t-1, t-2, t-3, t-7, t-14)
- Shifted rolling statistics (7-day and 14-day mean & std of demand and ending inventory)
- Rolling 14-day empirical stockout-risk frequency
- Pre-demand inventory position, expected end-of-day inventory, and depletion momentum
- Exogenous interaction terms (volatility x lead_time, disruption x demand)
- Deterministic one-hot encodings for warehouse_id and sku_id (safe on partial subsets)

Note: Post-demand realized columns (`daily_demand`, `ending_inventory`, `storage_utilization`,
`days_of_supply`) and target columns (`target_safety_stock`, `is_stockout_risk`,
`inventory_regime`) are strictly excluded from `get_feature_columns()`.
"""

from typing import List, Tuple
import numpy as np
import pandas as pd


KNOWN_WAREHOUSES: Tuple[str, ...] = ("WH_Central", "WH_North", "WH_South")
KNOWN_SKUS: Tuple[str, ...] = ("SKU_01", "SKU_02", "SKU_03")

REQUIRED_RAW_COLUMNS = {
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

EXCLUDED_FEATURE_COLUMNS = {
    # Identifiers & timestamps
    "date",
    "warehouse_id",
    "sku_id",
    # Post-demand same-day realized quantities (target leakage prevention)
    "daily_demand",
    "ending_inventory",
    "storage_utilization",
    "days_of_supply",
    # Targets
    "target_safety_stock",
    "is_stockout_risk",
    "inventory_regime",
}


def create_features(
    df: pd.DataFrame,
    lags: List[int] = [1, 2, 3, 7, 14],
    rolling_windows: List[int] = [7, 14],
) -> pd.DataFrame:
    missing = REQUIRED_RAW_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Input dataframe missing required columns: {sorted(missing)}")

    df_feat = df.copy()
    df_feat["date"] = pd.to_datetime(df_feat["date"])
    df_feat = df_feat.sort_values(by=["warehouse_id", "sku_id", "date"]).reset_index(drop=True)

    # 1. Cyclical calendar encodings
    df_feat["dow_sin"] = np.sin(2 * np.pi * df_feat["day_of_week"] / 7.0)
    df_feat["dow_cos"] = np.cos(2 * np.pi * df_feat["day_of_week"] / 7.0)
    df_feat["month_sin"] = np.sin(2 * np.pi * df_feat["month"] / 12.0)
    df_feat["month_cos"] = np.cos(2 * np.pi * df_feat["month"] / 12.0)

    # 2. Group-specific lag & rolling features (shifted by 1 to avoid same-day leakage)
    grp = df_feat.groupby(["warehouse_id", "sku_id"], sort=False)

    for lag in lags:
        df_feat[f"inv_lag_{lag}"] = grp["ending_inventory"].shift(lag)
        df_feat[f"dem_lag_{lag}"] = grp["daily_demand"].shift(lag)
        df_feat[f"ss_lag_{lag}"] = grp["target_safety_stock"].shift(lag)

    for w in rolling_windows:
        df_feat[f"dem_roll_mean_{w}"] = grp["daily_demand"].transform(
            lambda s: s.shift(1).rolling(window=w).mean()
        )
        df_feat[f"dem_roll_std_{w}"] = grp["daily_demand"].transform(
            lambda s: s.shift(1).rolling(window=w).std()
        )
        df_feat[f"inv_roll_mean_{w}"] = grp["ending_inventory"].transform(
            lambda s: s.shift(1).rolling(window=w).mean()
        )

    # Rolling 14-day empirical stockout-risk rate (strictly lagged)
    df_feat["risk_rate_14"] = grp["is_stockout_risk"].transform(
        lambda s: s.shift(1).rolling(window=14).mean()
    )

    # 3. Pre-demand Inventory Position & Depletion Momentum signals
    df_feat["inv_position"] = df_feat["beginning_inventory"] + df_feat["in_transit_inventory"]
    df_feat["inv_to_demand_ratio"] = df_feat["beginning_inventory"] / (df_feat["dem_roll_mean_7"] + 1e-4)
    df_feat["expected_ending_inv"] = np.maximum(0.0, df_feat["beginning_inventory"] - df_feat["dem_roll_mean_7"])
    df_feat["expected_dos"] = df_feat["expected_ending_inv"] / (df_feat["dem_roll_mean_7"] + 1e-4)
    df_feat["dem_momentum_7_14"] = (df_feat["dem_roll_mean_7"] + 1e-4) / (df_feat["dem_roll_mean_14"] + 1e-4)
    df_feat["inv_zscore_14"] = (
        (df_feat["inv_lag_1"] - df_feat["inv_roll_mean_14"]) / (df_feat["dem_roll_std_14"] + 1e-4)
    )

    # 4. Operational & Exogenous Interaction Features
    df_feat["lt_x_volatility"] = df_feat["lead_time_days"] * df_feat["demand_volatility_index"]
    df_feat["lt_demand_exposure"] = df_feat["lead_time_days"] * df_feat["dem_roll_mean_7"]
    df_feat["disruption_x_dem"] = df_feat["supply_disruption_signal"] * df_feat["dem_roll_mean_7"]
    df_feat["cost_asymmetry_ratio"] = df_feat["stockout_penalty_cost"] / (df_feat["unit_holding_cost"] + 1e-4)

    # 5. Deterministic one-hot encodings (always emits all known categories)
    for wh in KNOWN_WAREHOUSES:
        df_feat[f"wh_{wh}"] = (df_feat["warehouse_id"] == wh).astype(float)
    for sku in KNOWN_SKUS:
        df_feat[f"sku_{sku}"] = (df_feat["sku_id"] == sku).astype(float)

    df_feat = df_feat.dropna().reset_index(drop=True)
    return df_feat


def get_feature_columns(df_feat: pd.DataFrame) -> List[str]:
    return [c for c in df_feat.columns if c not in EXCLUDED_FEATURE_COLUMNS]


def prepare_train_test_split(
    df_feat: pd.DataFrame,
    test_days: int = 90,
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    if df_feat.empty:
        raise ValueError("Cannot split an empty feature dataframe.")
    if test_days < 1:
        raise ValueError("test_days must be >= 1.")

    max_date = df_feat["date"].max()
    cutoff_date = max_date - pd.Timedelta(days=test_days)
    train_df = df_feat[df_feat["date"] <= cutoff_date].copy().reset_index(drop=True)
    test_df = df_feat[df_feat["date"] > cutoff_date].copy().reset_index(drop=True)
    if train_df.empty or test_df.empty:
        raise ValueError(
            f"Chronological split with test_days={test_days} produced empty partition "
            f"(train={len(train_df)}, test={len(test_df)})."
        )
    feature_cols = get_feature_columns(df_feat)
    return train_df, test_df, feature_cols


def chronological_date_splits(
    dates: pd.Series,
    n_splits: int = 5,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Yields (train_idx, val_idx) pairs partitioned by contiguous chronological date blocks
    so all warehouses/SKUs on the same day stay in the same fold and adjacent days do not leak.
    """
    unique_dates = np.sort(pd.to_datetime(dates).unique())
    if len(unique_dates) < n_splits:
        raise ValueError(f"Need at least {n_splits} unique dates for {n_splits}-fold chronological CV.")
    date_blocks = np.array_split(unique_dates, n_splits)
    date_series = pd.to_datetime(dates).values
    splits = []
    for val_dates in date_blocks:
        val_mask = np.isin(date_series, val_dates)
        tr_idx = np.where(~val_mask)[0]
        va_idx = np.where(val_mask)[0]
        splits.append((tr_idx, va_idx))
    return splits


def fit_conformal_scale(
    y_true: np.ndarray,
    p10: np.ndarray,
    p90: np.ndarray,
    alpha: float = 0.20,
) -> float:
    """
    Fits normalized Conformalized Quantile Regression (CQR) multiplier q_hat
    on out-of-fold quantile predictions for target coverage (1 - alpha).
    """
    spread = np.maximum(p90 - p10, 1.0)
    scores = np.maximum(p10 - y_true, y_true - p90) / spread
    n = len(scores)
    q_level = min(1.0, (1.0 - alpha) * (1.0 + 1.0 / max(n, 1)))
    return float(max(0.0, np.quantile(scores, q_level)))


def apply_conformal_quantiles(
    p10: np.ndarray,
    p50: np.ndarray,
    p90: np.ndarray,
    conformal_scale: float,
    min_value: float = 5.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Applies fitted normalized CQR margin while preserving quantile monotonicity."""
    spread = np.maximum(p90 - p10, 1.0)
    p10_cal = np.maximum(min_value, p10 - conformal_scale * spread)
    p50_cal = np.maximum(p10_cal, p50)
    p90_cal = np.maximum(p50_cal, p90 + conformal_scale * spread)
    return p10_cal, p50_cal, p90_cal

