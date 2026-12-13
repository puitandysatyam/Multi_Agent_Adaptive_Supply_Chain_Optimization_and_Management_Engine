"""Stage 3a — Model Comparison (baselines vs gradient boosters).

Generates metrics CSV + comparison plots into:
  comparison/demandagent/lightgbm vs xgboost/

Run: python step3_model_comparison.py
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor

FEATURES_PATH = "data/processed/features.csv"
OUT_DIR = "comparison/demandagent/lightgbm vs xgboost"
QUANTILES = (0.1, 0.5, 0.9)
FEATURE_COLS = ["lag_1", "lag_7", "lag_14", "roll_mean_7", "roll_std_7",
                "roll_mean_14", "roll_std_14", "dow_sin", "dow_cos", "regime_z"]


def load_features():
    df = pd.read_csv(FEATURES_PATH)
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    return df


def seasonal_naive(train, test):
    last_week = train.set_index("InvoiceDate")["Quantity"]
    preds = []
    for d in test["InvoiceDate"]:
        prev = d - pd.Timedelta(days=7)
        preds.append(last_week.get(prev, np.nan))
    return np.array(preds, dtype=float)


def moving_avg_7(train, test):
    vals = train["Quantity"].tail(7).mean()
    return np.full(len(test), vals)


def fit_lgbm(train, features, q):
    model = LGBMRegressor(objective="quantile", alpha=q, n_estimators=200,
                          learning_rate=0.05, num_leaves=31, random_state=42, verbose=-1)
    model.fit(train[features], train["Quantity"])
    return model


def fit_xgb(train, features, q):
    model = XGBRegressor(objective="reg:quantileerror", quantile_alpha=q,
                         n_estimators=200, learning_rate=0.05, max_depth=6,
                         random_state=42, verbosity=0)
    model.fit(train[features], train["Quantity"])
    return model


def wape(y_true, y_pred):
    denom = np.sum(np.abs(y_true))
    if denom == 0:
        return np.nan
    return np.sum(np.abs(y_true - y_pred)) / denom


def pinball(y_true, y_pred, q):
    err = y_true - y_pred
    return np.mean(np.where(err >= 0, q * err, (q - 1) * err))


def coverage(y_true, lo, hi):
    return np.mean((y_true >= lo) & (y_true <= hi))


def rolling_backtest(df, n_cutoffs=4, horizon=14):
    results = []
    for sku in df["StockCode"].unique():
        sdf = df[df["StockCode"] == sku].sort_values("InvoiceDate").reset_index(drop=True)
        n = len(sdf)
        for i in range(n_cutoffs):
            cutoff = n - (n_cutoffs - i) * horizon - horizon
            if cutoff < 60:
                continue
            train = sdf.iloc[:cutoff]
            test = sdf.iloc[cutoff:cutoff + horizon]
            if len(test) < horizon:
                continue
            y = test["Quantity"].values
            sn = seasonal_naive(train, test)
            ma = moving_avg_7(train, test)
            lgb = {q: fit_lgbm(train, FEATURE_COLS, q).predict(test[FEATURE_COLS]) for q in QUANTILES}
            xgb = {q: fit_xgb(train, FEATURE_COLS, q).predict(test[FEATURE_COLS]) for q in QUANTILES}
            for name, p10, p50, p90 in [
                ("seasonal_naive", sn, sn, sn),
                ("moving_avg_7", ma, ma, ma),
                ("lightgbm", lgb[0.1], lgb[0.5], lgb[0.9]),
                ("xgboost", xgb[0.1], xgb[0.5], xgb[0.9]),
            ]:
                results.append({"sku": sku, "model": name,
                    "wape_p50": wape(y, p50),
                    "pinball_p10": pinball(y, p10, 0.1),
                    "pinball_p90": pinball(y, p90, 0.9),
                    "coverage_80": coverage(y, p10, p90)})
    return pd.DataFrame(results)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    df = load_features()
    res = rolling_backtest(df)
    res.to_csv(os.path.join(OUT_DIR, "per_fold_metrics.csv"), index=False)

    summary = res.groupby("model").agg(
        wape_p50=("wape_p50", "mean"),
        pinball_p10=("pinball_p10", "mean"),
        pinball_p90=("pinball_p90", "mean"),
        coverage_80=("coverage_80", "mean"),
    ).round(4)
    summary.to_csv(os.path.join(OUT_DIR, "summary_metrics.csv"))
    print(summary.sort_values("wape_p50"))

    # Plots
    fig, ax = plt.subplots(figsize=(8, 5))
    summary["wape_p50"].sort_values().plot(kind="bar", ax=ax, color="steelblue")
    ax.set_title("WAPE (P50) by Model — lower is better")
    ax.set_ylabel("WAPE")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "wape_p50.png"))
    plt.close()

    fig, ax = plt.subplots(figsize=(8, 5))
    summary[["pinball_p10", "pinball_p90"]].plot(kind="bar", ax=ax)
    ax.set_title("Pinball Loss by Model — lower is better")
    ax.set_ylabel("Pinball Loss")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "pinball_loss.png"))
    plt.close()

    fig, ax = plt.subplots(figsize=(8, 5))
    summary["coverage_80"].sort_values().plot(kind="bar", ax=ax, color="seagreen")
    ax.axhline(0.8, color="red", linestyle="--", label="target 0.8")
    ax.set_title("80% Interval Coverage — target 0.8")
    ax.set_ylabel("Coverage")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "coverage_80.png"))
    plt.close()

    print(f"\nOutputs saved to: {OUT_DIR}")


if __name__ == "__main__":
    main()