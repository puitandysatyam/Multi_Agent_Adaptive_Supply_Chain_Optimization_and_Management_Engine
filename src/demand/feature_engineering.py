"""Stage 2 — Feature Engineering for the Demand Agent.

Reads the daily SKU-level panel produced by Stage 1 (data/processed/daily_sku.csv)
and engineers the model-ready feature set. Every feature is computed *within* each
SKU group so that no cross-SKU leakage occurs, and all lag/rolling features use
.shift(1) BEFORE .rolling() so the current day's demand never leaks into its own
predictors (target leakage).

Literature justification:
- Cyclical encodings (dow_sin/dow_cos) follow standard time-series practice so the
  model sees Monday and Sunday as adjacent rather than 6 apart (Ghanbari et al. 2024).
- Lag features (1/7/14) capture short, weekly and bi-weekly demand memory, which is
  the dominant signal in retail demand (Yang et al. 2025).
- Strict .shift(1) before .rolling() prevents target leakage — a known source of
  inflated offline metrics that fail in production (Rahman et al. 2025).
- The regime Z-score (lag_1 vs 14-day rolling mean/std) is a lightweight anomaly/
  regime indicator feeding Brain 1 (regime classifier) in Stage 3 (Sheikh et al. 2025).
"""

import numpy as np
import pandas as pd

INPUT_PATH = "data/processed/daily_sku.csv"
OUTPUT_PATH = "data/processed/features.csv"


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer model-ready features from a daily SKU panel.

    Parameters
    ----------
    df : DataFrame with columns [StockCode, InvoiceDate, Quantity, AvgUnitPrice].

    Returns
    -------
    DataFrame with original columns plus engineered features, sorted by
    [StockCode, InvoiceDate]. Rows with NaNs introduced by lags/rolling are kept
    (dropna is left to the caller) so the caller controls warm-up handling.
    """
    df = df.copy()
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

    # Sort so groupby rolling/lag operations are temporally ordered per SKU.
    df = df.sort_values(["StockCode", "InvoiceDate"]).reset_index(drop=True)

    g = df.groupby("StockCode", group_keys=False)

    # --- Cyclical time encodings -------------------------------------------
    # Day-of-week as angle on the unit circle: Monday (0) and Sunday (6) end up
    # adjacent, avoiding the artificial 0->6 discontinuity of a raw integer dow.
    dow = df["InvoiceDate"].dt.dayofweek
    df["dow_sin"] = np.sin(2 * np.pi * dow / 7.0)
    df["dow_cos"] = np.cos(2 * np.pi * dow / 7.0)

    # --- Lag features (demand memory) --------------------------------------
    # lag_k = demand k days ago. Computed within SKU group to avoid cross-SKU bleed.
    for k in (1, 7, 14):
        df[f"lag_{k}"] = g["Quantity"].shift(k)

    # --- Rolling stats (strictly leakage-safe) ------------------------------
    # .shift(1) FIRST moves the series one day into the past, THEN .rolling()
    # aggregates only prior days. Reversing the order would include today's value.
    shifted_qty = g["Quantity"].shift(1)
    for window in (7, 14):
        df[f"roll_mean_{window}"] = shifted_qty.groupby(df["StockCode"]).transform(
            lambda s: s.rolling(window, min_periods=1).mean()
        )
        df[f"roll_std_{window}"] = shifted_qty.groupby(df["StockCode"]).transform(
            lambda s: s.rolling(window, min_periods=1).std()
        )

    # --- Regime / anomaly Z-score (Brain 1 input) --------------------------
    # How far yesterday's demand (lag_1) sits from the 14-day rolling mean, in
    # units of the 14-day rolling std. +1e-4 guards against division by zero on
    # flat-demand SKUs. High |z| => surge/slump regime.
    df["regime_z"] = (df["lag_1"] - df["roll_mean_14"]) / (df["roll_std_14"] + 1e-4)

    return df


def main() -> None:
    df = pd.read_csv(INPUT_PATH)
    features = build_features(df)
    # Keep rows; caller may dropna for warm-up. Here we drop fully-NaN lag rows
    # (first 14 days per SKU) since lag_14 is undefined there.
    features = features.dropna(subset=["lag_14"]).reset_index(drop=True)
    features.to_csv(OUTPUT_PATH, index=False)
    print(f"Saved {len(features)} rows -> {OUTPUT_PATH}")
    print(f"SKUs: {features['StockCode'].nunique()}")
    print(features.head())


if __name__ == "__main__":
    main()