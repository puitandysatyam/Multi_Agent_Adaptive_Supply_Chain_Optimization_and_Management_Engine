"""Stage 3b — Two-Brain Modeling (main script).

Brain 1: Regime Classifier (Normal / Surge / Slump) from regime_z.
Brain 2: Quantile Regressor (P10, P50, P90) using LightGBM (winner of comparison).

Run: python step3_modeling.py
Outputs: trained models saved to models/, metrics printed.
"""

import os
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

FEATURES_PATH = "data/processed/features.csv"
MODEL_DIR = "models"
FEATURE_COLS = ["lag_1", "lag_7", "lag_14", "roll_mean_7", "roll_std_7",
                "roll_mean_14", "roll_std_14", "dow_sin", "dow_cos", "regime_z"]
QUANTILES = (0.1, 0.5, 0.9)


def load_features():
    df = pd.read_csv(FEATURES_PATH)
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    return df


def classify_regime(z):
    # Brain 1: simple threshold classifier on regime_z (lag_1 vs 14-day mean/std).
    # |z| < 1.0  -> Normal
    # z >= 1.0   -> Surge (demand above recent norm)
    # z <= -1.0  -> Slump (demand below recent norm)
    if pd.isna(z):
        return "Normal"
    if z >= 1.0:
        return "Surge"
    if z <= -1.0:
        return "Slump"
    return "Normal"


def train_brain2(train):
    # Brain 2: one LightGBM quantile model per quantile (P10, P50, P90).
    models = {}
    for q in QUANTILES:
        m = LGBMRegressor(objective="quantile", alpha=q, n_estimators=200,
                          learning_rate=0.05, num_leaves=31, random_state=42, verbose=-1)
        m.fit(train[FEATURE_COLS], train["Quantity"])
        models[q] = m
    return models


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    df = load_features()

    # Brain 1: add regime label
    df["regime"] = df["regime_z"].apply(classify_regime)
    print("Regime distribution:")
    print(df["regime"].value_counts())

    # Train/test split: last 14 days per SKU held out for eval
    train_parts, test_parts = [], []
    for sku, g in df.groupby("StockCode"):
        g = g.sort_values("InvoiceDate")
        train_parts.append(g.iloc[:-14])
        test_parts.append(g.iloc[-14:])
    train = pd.concat(train_parts).reset_index(drop=True)
    test = pd.concat(test_parts).reset_index(drop=True)

    # Brain 2: train quantile models
    models = train_brain2(train)
    for q, m in models.items():
        joblib.dump(m, os.path.join(MODEL_DIR, f"lgbm_q{int(q*100)}.joblib"))

    # Evaluate on holdout
    preds = {q: models[q].predict(test[FEATURE_COLS]) for q in QUANTILES}
    y = test["Quantity"].values
    mae_p50 = np.mean(np.abs(y - preds[0.5]))
    coverage = np.mean((y >= preds[0.1]) & (y <= preds[0.9]))
    print(f"\nHoldout MAE (P50): {mae_p50:.2f}")
    print(f"Holdout 80% coverage (P10-P90): {coverage:.3f} (target 0.8)")
    print(f"Models saved to {MODEL_DIR}/")


if __name__ == "__main__":
    main()