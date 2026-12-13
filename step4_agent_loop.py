"""Stage 4 — Agent Loop & Interface (manual, no Google ADK).

Daily simulation payload, concept-drift detection, auto-retrain, Procurement handoff.

Innovation logged: see Obsidian 'Innovation - Auto-Retraining on Concept Drift'.
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
from datetime import timedelta

FEATURES_PATH = "data/processed/features.csv"
MODEL_DIR = "models"
HANDOFF_DIR = "handoff"
FEATURE_COLS = ["lag_1", "lag_7", "lag_14", "roll_mean_7", "roll_std_7",
                "roll_mean_14", "roll_std_14", "dow_sin", "dow_cos", "regime_z"]
QUANTILES = (0.1, 0.5, 0.9)


def load_features():
    df = pd.read_csv(FEATURES_PATH)
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    return df


def classify_regime(z):
    if pd.isna(z):
        return "Normal"
    if z >= 1.0:
        return "Surge"
    if z <= -1.0:
        return "Slump"
    return "Normal"


def load_models():
    models = {}
    for q in QUANTILES:
        models[q] = joblib.load(os.path.join(MODEL_DIR, f"lgbm_q{int(q*100)}.joblib"))
    return models


def run_day(row, models):
    """Produce the daily decision payload for one SKU-day."""
    X = pd.DataFrame([row[FEATURE_COLS].to_dict()])
    regime = classify_regime(row["regime_z"])
    p10 = float(models[0.1].predict(X)[0])
    p50 = float(models[0.5].predict(X)[0])
    p90 = float(models[0.9].predict(X)[0])
    payload = {
        "sku": row["StockCode"],
        "date": str(pd.to_datetime(row["InvoiceDate"]).date()),
        "regime": regime,
        "P10": round(p10, 2),
        "P50": round(p50, 2),
        "P90": round(p90, 2),
        "delta_P": round(p90 - p50, 2),
    }
    return payload


def handoff_payload(payload):
    """Format for Procurement Agent (Reetam): baseline from Supplier A, upside from B."""
    return {
        "sku": payload["sku"],
        "date": payload["date"],
        "regime": payload["regime"],
        "supplier_A_baseline": {"P10": payload["P10"], "P50": payload["P50"]},
        "supplier_B_flexible_upside": payload["delta_P"],
        "total_P90": payload["P90"],
    }


def detect_drift(history_df, baseline_mae, coverage_floor=0.65, mae_multiplier=1.5):
    """Return (drift_flag, reason). history_df has columns actual, p50, p10, p90."""
    if len(history_df) < 7:
        return False, "insufficient samples"
    recent = history_df.tail(7)
    mae = np.mean(np.abs(recent["actual"] - recent["p50"]))
    cov = np.mean((recent["actual"] >= recent["p10"]) & (recent["actual"] <= recent["p90"]))
    if mae > mae_multiplier * baseline_mae:
        return True, f"P50 MAE {mae:.1f} > {mae_multiplier}x baseline {baseline_mae:.1f}"
    if len(history_df) >= 14:
        cov14 = np.mean((history_df.tail(14)["actual"] >= history_df.tail(14)["p10"]) &
                        (history_df.tail(14)["actual"] <= history_df.tail(14)["p90"]))
        if cov14 < coverage_floor:
            return True, f"14-day coverage {cov14:.2f} < {coverage_floor}"
    return False, "ok"


def retrain(sku, df, models):
    """Retrain all quantile models for a SKU on the last 90 days."""
    sub = df[df["StockCode"] == sku].sort_values("InvoiceDate").tail(90)
    for q in QUANTILES:
        m = joblib.load(os.path.join(MODEL_DIR, f"lgbm_q{int(q*100)}.joblib"))
        m.fit(sub[FEATURE_COLS], sub["Quantity"])
        joblib.dump(m, os.path.join(MODEL_DIR, f"lgbm_q{int(q*100)}.joblib"))
    return models


def main():
    os.makedirs(HANDOFF_DIR, exist_ok=True)
    df = load_features()
    models = load_models()

    # Simulate one day per SKU (last available day)
    payloads = []
    for sku, g in df.groupby("StockCode"):
        row = g.sort_values("InvoiceDate").iloc[-1]
        p = run_day(row, models)
        payloads.append(p)
        hp = handoff_payload(p)
        with open(os.path.join(HANDOFF_DIR, f"{sku}.json"), "w") as f:
            json.dump(hp, f, indent=2)

    print("Daily payloads:")
    for p in payloads:
        print(p)
    print(f"\nHandoff files written to {HANDOFF_DIR}/")


if __name__ == "__main__":
    main()