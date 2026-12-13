"""
Benchmark Suite for Supplier Lead-Time Forecasting & Uncertainty Quantification.
Compares:
1. Independent Regressors (Ridge, RandomForest, GradientBoosting, HistGradientBoosting, MLP)
2. Coupled Joint Multi-Task Quantile Regressors (P10, P50, P90 conditioned on 3-Class Delay Regime Probabilities)

Outputs:
- reports/regression_metrics.csv
- reports/regression_metrics_multitask.csv
- reports/plots/lead_time_forecast_uncertainty.png
- reports/plots/lead_time_forecast_uncertainty_joint.png
- reports/plots/joint_vs_independent_leadtime_comparison.png
"""

import os
import sys
import tempfile
import warnings

# Avoid matplotlib cache permission errors in sandboxed/restricted environments
os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), ".matplotlib"))

# Ensure src directory is in sys.path
_SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

PROJECT_ROOT = os.path.abspath(os.path.join(_SRC_DIR, ".."))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    HistGradientBoostingClassifier,
)
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from features import create_features, prepare_train_test_split

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", palette="muted")


def smape(y_true, y_pred):
    return float(100.0 * np.mean(2.0 * np.abs(y_pred - y_true) / (np.abs(y_true) + np.abs(y_pred) + 1e-8)))


def pinball_loss(y_true, y_pred, q):
    diff = y_true - y_pred
    return float(np.mean(np.maximum(q * diff, (q - 1.0) * diff)))


def main():
    plots_dir = os.path.join(PROJECT_ROOT, "reports", "plots")
    os.makedirs(plots_dir, exist_ok=True)
    reports_dir = os.path.join(PROJECT_ROOT, "reports")
    os.makedirs(reports_dir, exist_ok=True)

    data_path = "data/procurement_dataset.csv"
    if not os.path.exists(data_path):
        data_path = os.path.join(PROJECT_ROOT, "data", "procurement_dataset.csv")

    df_raw = pd.read_csv(data_path)
    df_feat = create_features(df_raw)
    train_df, test_df, feature_cols = prepare_train_test_split(df_feat, test_days=90)

    X_train = train_df[feature_cols].values
    y_train = train_df["actual_lead_time"].values
    y_train_regime = train_df["delay_regime"].values

    X_test = test_df[feature_cols].values
    y_test = test_df["actual_lead_time"].values

    # 1. Independent Regression Benchmark
    models = {
        "Ridge": Pipeline([("scaler", StandardScaler()), ("reg", Ridge(alpha=1.0))]),
        "RandomForest": RandomForestRegressor(n_estimators=180, max_depth=10, random_state=42, n_jobs=-1),
        "GradientBoosting": GradientBoostingRegressor(n_estimators=150, max_depth=4, learning_rate=0.07, random_state=42),
        "HistGradientBoosting": HistGradientBoostingRegressor(max_iter=180, max_depth=6, learning_rate=0.07, random_state=42),
        "MLP_Regressor": Pipeline([
            ("scaler", StandardScaler()),
            ("reg", MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=300, early_stopping=True, random_state=42)),
        ]),
    }

    ind_rows = []
    ind_preds = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = np.maximum(1.0, model.predict(X_test))
        ind_preds[name] = pred
        ind_rows.append({
            "Model": name,
            "MAE_Days": round(mean_absolute_error(y_test, pred), 4),
            "RMSE_Days": round(float(np.sqrt(mean_squared_error(y_test, pred))), 4),
            "sMAPE_Pct": round(smape(y_test, pred), 4),
            "R2": round(r2_score(y_test, pred), 4),
        })

    df_ind = pd.DataFrame(ind_rows).sort_values("MAE_Days")
    df_ind.to_csv(os.path.join(reports_dir, "regression_metrics.csv"), index=False)
    print("=== Independent Lead-Time Regression Benchmark ===")
    print(df_ind.to_string(index=False))

    # Independent Quantile Forecast (HistGradientBoosting quantile)
    ind_q10 = HistGradientBoostingRegressor(loss="quantile", quantile=0.10, max_iter=180, max_depth=6, learning_rate=0.07, random_state=42).fit(X_train, y_train)
    ind_q50 = HistGradientBoostingRegressor(loss="quantile", quantile=0.50, max_iter=180, max_depth=6, learning_rate=0.07, random_state=42).fit(X_train, y_train)
    ind_q90 = HistGradientBoostingRegressor(loss="quantile", quantile=0.90, max_iter=180, max_depth=6, learning_rate=0.07, random_state=42).fit(X_train, y_train)

    p10_ind = np.maximum(1.0, ind_q10.predict(X_test))
    p50_ind = np.maximum(p10_ind, ind_q50.predict(X_test))
    p90_ind = np.maximum(p50_ind, ind_q90.predict(X_test))

    # 2. Coupled Joint Multi-Task Quantile Regressors (using Out-of-Fold Regime Probabilities)
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    oof_probs = np.zeros((len(X_train), 3))
    for tr_idx, va_idx in kf.split(X_train):
        clf_fold = HistGradientBoostingClassifier(
            max_iter=180, max_depth=6, learning_rate=0.07, class_weight="balanced", random_state=42
        )
        clf_fold.fit(X_train[tr_idx], y_train_regime[tr_idx])
        oof_probs[va_idx] = clf_fold.predict_proba(X_train[va_idx])

    clf_full = HistGradientBoostingClassifier(
        max_iter=180, max_depth=6, learning_rate=0.07, class_weight="balanced", random_state=42
    ).fit(X_train, y_train_regime)
    test_probs = clf_full.predict_proba(X_test)

    X_train_joint = np.hstack([X_train, oof_probs])
    X_test_joint = np.hstack([X_test, test_probs])

    j_q10 = HistGradientBoostingRegressor(loss="quantile", quantile=0.10, max_iter=180, max_depth=6, learning_rate=0.07, random_state=42).fit(X_train_joint, y_train)
    j_q50 = HistGradientBoostingRegressor(loss="quantile", quantile=0.50, max_iter=180, max_depth=6, learning_rate=0.07, random_state=42).fit(X_train_joint, y_train)
    j_q90 = HistGradientBoostingRegressor(loss="quantile", quantile=0.90, max_iter=180, max_depth=6, learning_rate=0.07, random_state=42).fit(X_train_joint, y_train)
    j_l2 = HistGradientBoostingRegressor(max_iter=180, max_depth=6, learning_rate=0.07, random_state=42).fit(X_train_joint, y_train)

    p10_j = np.maximum(1.0, j_q10.predict(X_test_joint))
    p50_j = np.maximum(p10_j, j_q50.predict(X_test_joint))
    p90_j = np.maximum(p50_j, j_q90.predict(X_test_joint))
    l2_j = np.maximum(1.0, j_l2.predict(X_test_joint))

    cov_ind = float(np.mean((y_test >= p10_ind) & (y_test <= p90_ind)) * 100.0)
    cov_j = float(np.mean((y_test >= p10_j) & (y_test <= p90_j)) * 100.0)

    mt_rows = [
        {
            "Architecture": "Independent HistGB Quantile (P50)",
            "MAE_Days": round(mean_absolute_error(y_test, p50_ind), 4),
            "RMSE_Days": round(float(np.sqrt(mean_squared_error(y_test, p50_ind))), 4),
            "sMAPE_Pct": round(smape(y_test, p50_ind), 4),
            "Pinball_P10": round(pinball_loss(y_test, p10_ind, 0.10), 4),
            "Pinball_P50": round(pinball_loss(y_test, p50_ind, 0.50), 4),
            "Pinball_P90": round(pinball_loss(y_test, p90_ind, 0.90), 4),
            "Coverage_80Pct": round(cov_ind, 2),
        },
        {
            "Architecture": "Joint Multi-Task Coupled Quantile (P50)",
            "MAE_Days": round(mean_absolute_error(y_test, p50_j), 4),
            "RMSE_Days": round(float(np.sqrt(mean_squared_error(y_test, p50_j))), 4),
            "sMAPE_Pct": round(smape(y_test, p50_j), 4),
            "Pinball_P10": round(pinball_loss(y_test, p10_j, 0.10), 4),
            "Pinball_P50": round(pinball_loss(y_test, p50_j, 0.50), 4),
            "Pinball_P90": round(pinball_loss(y_test, p90_j, 0.90), 4),
            "Coverage_80Pct": round(cov_j, 2),
        },
        {
            "Architecture": "Joint Multi-Task Coupled L2 Mean",
            "MAE_Days": round(mean_absolute_error(y_test, l2_j), 4),
            "RMSE_Days": round(float(np.sqrt(mean_squared_error(y_test, l2_j))), 4),
            "sMAPE_Pct": round(smape(y_test, l2_j), 4),
            "Pinball_P10": np.nan,
            "Pinball_P50": round(pinball_loss(y_test, l2_j, 0.50), 4),
            "Pinball_P90": np.nan,
            "Coverage_80Pct": np.nan,
        },
    ]
    df_mt = pd.DataFrame(mt_rows)
    df_mt.to_csv(os.path.join(reports_dir, "regression_metrics_multitask.csv"), index=False)
    print("\n=== Joint Multi-Task vs Independent Quantile Benchmark ===")
    print(df_mt.to_string(index=False))

    # Plots for Supplier_Gamma + SKU_01 (highest disruption visibility) over 90-day test set
    mask = (test_df["supplier_id"] == "Supplier_Gamma") & (test_df["sku_id"] == "SKU_01")
    dates = test_df.loc[mask, "date"]
    y_sub = y_test[mask.values]

    # Plot 1: Independent uncertainty
    plt.figure(figsize=(11, 4.8))
    plt.plot(dates, y_sub, color="#1f2937", lw=1.8, label="Actual Lead Time (Days)")
    plt.plot(dates, p50_ind[mask.values], color="#2563eb", lw=1.8, linestyle="--", label="Independent P50 Forecast")
    plt.fill_between(dates, p10_ind[mask.values], p90_ind[mask.values], color="#60a5fa", alpha=0.28, label="80% Uncertainty Band (P10–P90)")
    plt.axhline(8.0, color="#6b7280", linestyle=":", lw=1.2, label="Promised Lead Time (8.0d)")
    plt.title("Independent Lead-Time Forecast & Uncertainty — Supplier_Gamma / SKU_01", fontweight="bold")
    plt.xlabel("Date")
    plt.ylabel("Lead Time (Days)")
    plt.legend(loc="upper left")
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "lead_time_forecast_uncertainty.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # Plot 2: Joint Multi-Task uncertainty
    plt.figure(figsize=(11, 4.8))
    plt.plot(dates, y_sub, color="#1f2937", lw=1.8, label="Actual Lead Time (Days)")
    plt.plot(dates, p50_j[mask.values], color="#059669", lw=2.0, label="Joint Multi-Task P50 Forecast")
    plt.fill_between(dates, p10_j[mask.values], p90_j[mask.values], color="#34d399", alpha=0.28, label="Joint 80% Uncertainty Band (P10–P90)")
    plt.axhline(8.0, color="#6b7280", linestyle=":", lw=1.2, label="Promised Lead Time (8.0d)")
    plt.title("Joint Multi-Task Coupled Lead-Time Forecast — Supplier_Gamma / SKU_01", fontweight="bold")
    plt.xlabel("Date")
    plt.ylabel("Lead Time (Days)")
    plt.legend(loc="upper left")
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "lead_time_forecast_uncertainty_joint.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # Plot 3: Direct Comparison (Independent vs Joint)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    axes[0].plot(dates, y_sub, color="#111827", lw=1.8, label="Actual")
    axes[0].plot(dates, p50_ind[mask.values], color="#2563eb", lw=1.6, linestyle="--", label="Independent P50")
    axes[0].plot(dates, p50_j[mask.values], color="#dc2626", lw=1.6, label="Joint Multi-Task P50")
    axes[0].set_title("Test-Period Disruption Tracking (Supplier_Gamma)", fontweight="bold")
    axes[0].set_xlabel("Date")
    axes[0].set_ylabel("Lead Time (Days)")
    axes[0].legend()
    axes[0].tick_params(axis="x", rotation=25)

    metrics_names = ["MAE (Days)", "RMSE (Days)", "Pinball P90"]
    ind_vals = [mean_absolute_error(y_test, p50_ind), float(np.sqrt(mean_squared_error(y_test, p50_ind))), pinball_loss(y_test, p90_ind, 0.90)]
    j_vals = [mean_absolute_error(y_test, p50_j), float(np.sqrt(mean_squared_error(y_test, p50_j))), pinball_loss(y_test, p90_j, 0.90)]
    x = np.arange(len(metrics_names))
    w = 0.34
    axes[1].bar(x - w / 2, ind_vals, w, label="Independent Quantile", color="#3b82f6")
    axes[1].bar(x + w / 2, j_vals, w, label="Joint Multi-Task", color="#10b981")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(metrics_names)
    axes[1].set_title("Error Comparison Across Full 90-Day Test Set", fontweight="bold")
    axes[1].set_ylabel("Error (Lower is Better)")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "joint_vs_independent_leadtime_comparison.png"), dpi=150, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    main()
