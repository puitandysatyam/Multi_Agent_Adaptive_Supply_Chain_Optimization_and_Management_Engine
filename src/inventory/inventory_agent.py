"""
Inventory Agent Module for Adaptive Multi-Agent Supply Chain Optimization.
Joint Multi-Task Stockout Risk & Safety Stock Predictor + Multi-Warehouse MILP Rebalancing Optimizer.

Key Capabilities:
1. 3-Class Inventory Health Regime Detection (0: Healthy, 1: Low Stock, 2: Critical Stockout Risk)
2. Coupled Multi-Task Safety Stock Quantile Forecasting (P10, P50, P90 conditioned on regime probabilities)
   with Conformalized Quantile Regression (CQR) calibration
3. Optional PyTorch DeepInventoryNet multi-task backend
4. Multi-Warehouse Dynamic Replenishment & Lateral Transshipment MILP Optimizer
5. Procurement & Demand Agent Interface (single-SKU and network-wide multi-SKU order requests)
6. Per-(Warehouse, SKU) Online Concept Drift Detection via Statistical Hoeffding Bound
7. Full-State Model Persistence (save/load via joblib)
"""

import os
from typing import Any, Dict, List, Optional
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error

try:
    from src.features import (
        apply_conformal_quantiles,
        chronological_date_splits,
        create_features,
        fit_conformal_scale,
        prepare_train_test_split,
    )
    from src.inventory_optimizer import MultiWarehouseInventoryOptimizer
    from src.deep_multitask_agent import DeepInventoryPredictor
except ImportError:
    from features import (
        apply_conformal_quantiles,
        chronological_date_splits,
        create_features,
        fit_conformal_scale,
        prepare_train_test_split,
    )
    from inventory_optimizer import MultiWarehouseInventoryOptimizer
    from deep_multitask_agent import DeepInventoryPredictor

sns.set_theme(style="whitegrid", palette="muted")


class InventoryAgent:
    def __init__(
        self,
        agent_id: str = "InventoryAgent_Alpha",
        horizon_days: int = 7,
        transshipment_unit_cost: float = 1.45,
        holding_horizon_weight: float = 1.0,
        drift_window_size: int = 30,
    ):
        self.agent_id = agent_id
        self.is_trained = False

        # Joint Multi-Task Models
        self.classifier: Optional[HistGradientBoostingClassifier] = None
        self.regressor_p10: Optional[HistGradientBoostingRegressor] = None
        self.regressor_p50: Optional[HistGradientBoostingRegressor] = None
        self.regressor_p90: Optional[HistGradientBoostingRegressor] = None
        self.regressor_l2: Optional[HistGradientBoostingRegressor] = None
        self.conformal_scale: float = 0.0

        self.feature_cols: List[str] = []
        self.class_names = ["Healthy", "Low Stock", "Critical Stockout"]

        # Optional PyTorch backend
        self.deep_predictor: Optional[DeepInventoryPredictor] = None

        # Multi-Warehouse MILP Optimizer
        self.optimizer = MultiWarehouseInventoryOptimizer(
            horizon_days=horizon_days,
            transshipment_unit_cost=transshipment_unit_cost,
            holding_horizon_weight=holding_horizon_weight,
        )

        # Hoeffding drift monitoring buffers (isolated per warehouse-SKU stream)
        self.drift_window_size: int = drift_window_size
        self.drift_buffers: Dict[str, List[float]] = {}
        self.recent_errors: List[float] = []  # alias for global stream compatibility

    def attach_deep_predictor(self, checkpoint_path: str = "models/deep_multitask/deep_inventory_net.pth") -> None:
        self.deep_predictor = DeepInventoryPredictor(checkpoint_path)

    def train(self, data_path: str = "data/inventory_dataset.csv", test_days: int = 90) -> Dict[str, float]:
        """Trains the coupled Multi-Task Stockout Risk & Safety Stock Engine with CQR calibration."""
        print(f"[{self.agent_id}] Training Joint Multi-Task Inventory Models on '{data_path}'...")
        df_raw = pd.read_csv(data_path)
        df_feat = create_features(df_raw)
        train_df, test_df, feature_cols = prepare_train_test_split(df_feat, test_days=test_days)

        self.feature_cols = feature_cols
        X_train = train_df[feature_cols].values
        y_train_ss = train_df["target_safety_stock"].values
        y_train_regime = train_df["inventory_regime"].values

        # Chronological date-block out-of-fold regime probabilities (zero temporal leakage)
        splits = chronological_date_splits(train_df["date"], n_splits=5)
        oof_probs = np.zeros((len(X_train), 3))
        for tr_idx, va_idx in splits:
            fold_clf = HistGradientBoostingClassifier(
                max_iter=180, max_depth=6, learning_rate=0.07, class_weight="balanced", random_state=42
            )
            fold_clf.fit(X_train[tr_idx], y_train_regime[tr_idx])
            oof_probs[va_idx] = fold_clf.predict_proba(X_train[va_idx])

        # 1. Final 3-Class Inventory Regime Classifier
        self.classifier = HistGradientBoostingClassifier(
            max_iter=180, max_depth=6, learning_rate=0.07, class_weight="balanced", random_state=42
        )
        self.classifier.fit(X_train, y_train_regime)

        X_train_coupled = np.hstack([X_train, oof_probs])

        # Fit OOF P10/P90 for Conformalized Quantile Regression (CQR) calibration
        oof_p10 = np.zeros(len(X_train))
        oof_p90 = np.zeros(len(X_train))
        for tr_idx, va_idx in splits:
            q10_f = HistGradientBoostingRegressor(
                loss="quantile", quantile=0.10, max_iter=180, max_depth=6, learning_rate=0.07, random_state=42
            ).fit(X_train_coupled[tr_idx], y_train_ss[tr_idx])
            q90_f = HistGradientBoostingRegressor(
                loss="quantile", quantile=0.90, max_iter=180, max_depth=6, learning_rate=0.07, random_state=42
            ).fit(X_train_coupled[tr_idx], y_train_ss[tr_idx])
            oof_p10[va_idx] = np.maximum(5.0, q10_f.predict(X_train_coupled[va_idx]))
            oof_p90[va_idx] = np.maximum(oof_p10[va_idx], q90_f.predict(X_train_coupled[va_idx]))

        self.conformal_scale = fit_conformal_scale(y_train_ss, oof_p10, oof_p90, alpha=0.20)

        # 2. Coupled Quantile Regressors (P10, P50, P90) + L2 Mean
        self.regressor_p10 = HistGradientBoostingRegressor(
            loss="quantile", quantile=0.10, max_iter=180, max_depth=6, learning_rate=0.07, random_state=42
        ).fit(X_train_coupled, y_train_ss)

        self.regressor_p50 = HistGradientBoostingRegressor(
            loss="quantile", quantile=0.50, max_iter=180, max_depth=6, learning_rate=0.07, random_state=42
        ).fit(X_train_coupled, y_train_ss)

        self.regressor_p90 = HistGradientBoostingRegressor(
            loss="quantile", quantile=0.90, max_iter=180, max_depth=6, learning_rate=0.07, random_state=42
        ).fit(X_train_coupled, y_train_ss)

        self.regressor_l2 = HistGradientBoostingRegressor(
            max_iter=180, max_depth=6, learning_rate=0.07, random_state=42
        ).fit(X_train_coupled, y_train_ss)

        self.is_trained = True

        # Out-of-time validation summary on held-out test set
        preds = self.predict_batch_risk(test_df)
        y_te_reg = test_df["inventory_regime"].values
        y_te_ss = test_df["target_safety_stock"].values
        pred_reg = np.array([p["predicted_regime_id"] for p in preds])
        p10_te = np.array([p["predicted_ss_p10"] for p in preds])
        p50_te = np.array([p["predicted_ss_p50"] for p in preds])
        p90_te = np.array([p["predicted_ss_p90"] for p in preds])

        eval_summary = {
            "train_samples": int(len(X_train)),
            "test_samples": int(len(test_df)),
            "num_features": int(len(feature_cols)),
            "conformal_scale": round(self.conformal_scale, 4),
            "test_regime_accuracy": round(float(accuracy_score(y_te_reg, pred_reg)), 4),
            "test_regime_macro_f1": round(float(f1_score(y_te_reg, pred_reg, average="macro", zero_division=0)), 4),
            "test_ss_mae": round(float(mean_absolute_error(y_te_ss, p50_te)), 4),
            "test_coverage_80pct": round(float(np.mean((y_te_ss >= p10_te) & (y_te_ss <= p90_te)) * 100.0), 2),
        }
        print(
            f"[{self.agent_id}] Trained on {len(X_train)} samples ({len(feature_cols)} leakage-free features). "
            f"OOT Test -> Acc: {eval_summary['test_regime_accuracy']:.4f}, "
            f"Macro-F1: {eval_summary['test_regime_macro_f1']:.4f}, "
            f"SS MAE: {eval_summary['test_ss_mae']:.2f}, "
            f"80% Cov: {eval_summary['test_coverage_80pct']:.2f}%"
        )
        return eval_summary

    def save(self, model_dir: str = "models/inventory_agent") -> str:
        if not self.is_trained:
            raise RuntimeError("Agent must be trained before saving.")
        os.makedirs(model_dir, exist_ok=True)
        bundle = {
            "agent_id": self.agent_id,
            "feature_cols": self.feature_cols,
            "classifier": self.classifier,
            "regressor_p10": self.regressor_p10,
            "regressor_p50": self.regressor_p50,
            "regressor_p90": self.regressor_p90,
            "regressor_l2": self.regressor_l2,
            "conformal_scale": self.conformal_scale,
            "class_names": self.class_names,
            "drift_window_size": self.drift_window_size,
            "optimizer_config": {
                "horizon_days": self.optimizer.horizon_days,
                "transshipment_unit_cost": self.optimizer.transshipment_unit_cost,
                "holding_horizon_weight": self.optimizer.holding_horizon_weight,
            },
        }
        path = os.path.join(model_dir, "inventory_agent_models.joblib")
        joblib.dump(bundle, path)
        print(f"[{self.agent_id}] Model bundle saved -> {path}")
        return path

    def load(self, model_dir: str = "models/inventory_agent") -> None:
        path = os.path.join(model_dir, "inventory_agent_models.joblib")
        if not os.path.exists(path):
            raise FileNotFoundError(f"Saved model bundle not found at: {path}")
        bundle = joblib.load(path)
        self.agent_id = bundle["agent_id"]
        self.feature_cols = bundle["feature_cols"]
        self.classifier = bundle["classifier"]
        self.regressor_p10 = bundle["regressor_p10"]
        self.regressor_p50 = bundle["regressor_p50"]
        self.regressor_p90 = bundle["regressor_p90"]
        self.regressor_l2 = bundle["regressor_l2"]
        self.conformal_scale = float(bundle.get("conformal_scale", 0.0))
        self.class_names = bundle["class_names"]
        self.drift_window_size = int(bundle.get("drift_window_size", 30))
        opt_cfg = bundle.get("optimizer_config", {})
        if opt_cfg:
            self.optimizer = MultiWarehouseInventoryOptimizer(
                horizon_days=int(opt_cfg.get("horizon_days", 7)),
                transshipment_unit_cost=float(opt_cfg.get("transshipment_unit_cost", 1.45)),
                holding_horizon_weight=float(opt_cfg.get("holding_horizon_weight", 1.0)),
            )
        self.is_trained = True

    def predict_batch_risk(
        self,
        df_rows: pd.DataFrame,
        backend: str = "histgb",
    ) -> List[Dict[str, Any]]:
        """Vectorized batch prediction of 3-class regime probabilities and P10/P50/P90 safety stock."""
        if df_rows.empty:
            raise ValueError("Input dataframe for prediction cannot be empty.")

        if backend == "deep_multitask":
            if self.deep_predictor is None:
                raise RuntimeError("DeepInventoryPredictor not attached. Call attach_deep_predictor() first.")
            probs, p10, p50, p90 = self.deep_predictor.predict_batch(df_rows)
        elif backend == "histgb":
            if not self.is_trained:
                raise RuntimeError("Agent is not trained.")
            missing_cols = set(self.feature_cols) - set(df_rows.columns)
            if missing_cols:
                raise ValueError(f"Missing feature columns in prediction input: {sorted(missing_cols)}")

            X = df_rows[self.feature_cols].values
            probs = self.classifier.predict_proba(X)
            X_coupled = np.hstack([X, probs])

            p10_raw = np.maximum(5.0, self.regressor_p10.predict(X_coupled))
            p50_raw = np.maximum(p10_raw, self.regressor_p50.predict(X_coupled))
            p90_raw = np.maximum(p50_raw, self.regressor_p90.predict(X_coupled))
            p10, p50, p90 = apply_conformal_quantiles(p10_raw, p50_raw, p90_raw, self.conformal_scale)
        else:
            raise ValueError(f"Unknown prediction backend '{backend}'. Expected 'histgb' or 'deep_multitask'.")

        results: List[Dict[str, Any]] = []
        for idx in range(len(df_rows)):
            regime_idx = int(np.argmax(probs[idx]))
            p10_i = float(p10[idx])
            p50_i = float(p50[idx])
            p90_i = float(p90[idx])
            results.append({
                "predicted_regime_id": regime_idx,
                "predicted_regime_label": self.class_names[regime_idx],
                "prob_healthy": round(float(probs[idx, 0]), 4),
                "prob_low_stock": round(float(probs[idx, 1]), 4),
                "prob_critical_stockout": round(float(probs[idx, 2]), 4),
                "predicted_ss_p10": round(p10_i, 2),
                "predicted_ss_p50": round(p50_i, 2),
                "predicted_ss_p90": round(p90_i, 2),
                "uncertainty_band_units": round(p90_i - p10_i, 2),
            })
        return results

    def predict_warehouse_risk(
        self,
        row_features: pd.DataFrame,
        backend: str = "histgb",
    ) -> Dict[str, Any]:
        """Predicts 3-class inventory regime probabilities and P10/P50/P90 safety stock for a single row."""
        if len(row_features) != 1:
            raise ValueError(
                f"predict_warehouse_risk expects exactly 1 row (got {len(row_features)}). "
                "Use predict_batch_risk() for multi-row inference."
            )
        return self.predict_batch_risk(row_features, backend=backend)[0]

    def check_concept_drift(
        self,
        actual_ss: float,
        predicted_ss_p50: float,
        confidence_delta: float = 0.05,
        warehouse_id: Optional[str] = None,
        sku_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Online Hoeffding-bound concept drift detector for safety-stock prediction errors.
        Tracks separate error windows per (warehouse_id, sku_id) stream to avoid cross-SKU scale bias.
        """
        if not (0.0 < confidence_delta < 1.0):
            raise ValueError("confidence_delta must be strictly in (0, 1).")

        key = f"{warehouse_id}:{sku_id}" if (warehouse_id or sku_id) else "global"
        buf = self.drift_buffers.setdefault(key, [])

        abs_err = abs(float(actual_ss) - float(predicted_ss_p50))
        buf.append(abs_err)
        if key == "global":
            self.recent_errors = buf

        if len(buf) < self.drift_window_size:
            return {"stream_key": key, "drift_detected": False, "samples": len(buf)}

        window = buf[-self.drift_window_size:]
        half = self.drift_window_size // 2
        mean_prev = float(np.mean(window[:half]))
        mean_curr = float(np.mean(window[half:]))
        err_range = max(window) - min(window) + 1e-6
        epsilon = err_range * np.sqrt(np.log(1.0 / confidence_delta) / (2.0 * half))
        drift = (mean_curr - mean_prev) > epsilon
        return {
            "stream_key": key,
            "drift_detected": bool(drift),
            "mean_prev_error": round(mean_prev, 3),
            "mean_curr_error": round(mean_curr, 3),
            "hoeffding_threshold": round(float(epsilon), 3),
        }

    def generate_inventory_proposal(
        self,
        df_feat: pd.DataFrame,
        target_date: str,
        sku_id: str,
        backend: str = "histgb",
    ) -> Dict[str, Any]:
        """
        Evaluates all regional warehouses for a given SKU on target_date,
        runs ML Stockout Risk + Safety Stock Prediction, and solves the
        Multi-Warehouse Replenishment & Transshipment MILP.
        """
        target_ts = pd.to_datetime(target_date)
        subset = df_feat[(pd.to_datetime(df_feat["date"]) == target_ts) & (df_feat["sku_id"] == sku_id)].copy()
        if subset.empty:
            raise ValueError(f"No warehouse state found for {sku_id} on {target_date}")

        preds = self.predict_batch_risk(subset, backend=backend)

        wh_states = []
        wh_risk_cards = []
        for (_, row), pred in zip(subset.iterrows(), preds):
            wh_states.append({
                "warehouse_id": row["warehouse_id"],
                "current_inventory": float(row["ending_inventory"]),
                "in_transit_inventory": float(row["in_transit_inventory"]),
                "daily_demand": float(row["daily_demand"]),
                "capacity": float(row["warehouse_capacity"]),
                "unit_holding_cost": float(row["unit_holding_cost"]),
                "stockout_penalty_cost": float(row["stockout_penalty_cost"]),
                "ordering_cost": float(row["ordering_cost"]),
                "lead_time_days": float(row["lead_time_days"]),
                "predicted_ss_p50": pred["predicted_ss_p50"],
                "predicted_ss_p90": pred["predicted_ss_p90"],
                "prob_critical_stockout": pred["prob_critical_stockout"],
            })
            wh_risk_cards.append({"warehouse_id": row["warehouse_id"], **pred})

        opt_plan = self.optimizer.optimize_replenishment(wh_states)
        base_plan = self.optimizer.baseline_static_reorder_policy(wh_states)

        savings = base_plan["total_cost_usd"] - opt_plan["total_cost_usd"]
        savings_pct = 100.0 * savings / max(base_plan["total_cost_usd"], 1e-6)

        return {
            "agent_id": self.agent_id,
            "date": str(target_date),
            "sku_id": sku_id,
            "backend": backend,
            "warehouse_risk_predictions": wh_risk_cards,
            "milp_optimal_plan": opt_plan,
            "static_baseline_plan": base_plan,
            "cost_savings_usd": round(savings, 2),
            "cost_savings_pct": round(savings_pct, 2),
            "procurement_order_request_qty": opt_plan["total_reorder_qty"],
        }

    def generate_network_replenishment_plan(
        self,
        df_feat: pd.DataFrame,
        target_date: str,
        backend: str = "histgb",
    ) -> Dict[str, Any]:
        """Generates a consolidated multi-SKU procurement & rebalancing plan for Procurement Agent handoff."""
        target_ts = pd.to_datetime(target_date)
        day_rows = df_feat[pd.to_datetime(df_feat["date"]) == target_ts]
        if day_rows.empty:
            raise ValueError(f"No warehouse data found for date {target_date}")

        skus = sorted(day_rows["sku_id"].unique().tolist())
        sku_proposals: Dict[str, Dict[str, Any]] = {}
        sku_order_requests: Dict[str, float] = {}
        total_milp_cost = 0.0
        total_static_cost = 0.0

        for sku in skus:
            prop = self.generate_inventory_proposal(df_feat, target_date, sku, backend=backend)
            sku_proposals[sku] = prop
            sku_order_requests[sku] = prop["procurement_order_request_qty"]
            total_milp_cost += prop["milp_optimal_plan"]["total_cost_usd"]
            total_static_cost += prop["static_baseline_plan"]["total_cost_usd"]

        total_savings = total_static_cost - total_milp_cost
        total_savings_pct = 100.0 * total_savings / max(total_static_cost, 1e-6)

        return {
            "agent_id": self.agent_id,
            "date": str(target_date),
            "sku_order_requests": sku_order_requests,
            "total_milp_cost_usd": round(total_milp_cost, 2),
            "total_static_cost_usd": round(total_static_cost, 2),
            "total_savings_usd": round(total_savings, 2),
            "total_savings_pct": round(total_savings_pct, 2),
            "sku_proposals": sku_proposals,
        }

    def run_rolling_backtest(
        self,
        df_feat: pd.DataFrame,
        test_days: int = 90,
        backend: str = "histgb",
    ) -> Dict[str, Any]:
        """Simulates day-by-day inference + per-(warehouse, SKU) drift monitoring over the test window."""
        _, test_df, _ = prepare_train_test_split(df_feat, test_days=test_days)
        test_sorted = test_df.sort_values(["date", "warehouse_id", "sku_id"]).reset_index(drop=True)
        preds = self.predict_batch_risk(test_sorted, backend=backend)

        drift_events = []
        for (_, row), pred in zip(test_sorted.iterrows(), preds):
            res = self.check_concept_drift(
                actual_ss=float(row["target_safety_stock"]),
                predicted_ss_p50=pred["predicted_ss_p50"],
                warehouse_id=row["warehouse_id"],
                sku_id=row["sku_id"],
            )
            if res["drift_detected"]:
                drift_events.append({
                    "date": str(row["date"].date()),
                    "stream": res["stream_key"],
                    "mean_prev_error": res["mean_prev_error"],
                    "mean_curr_error": res["mean_curr_error"],
                })

        y_true_reg = test_sorted["inventory_regime"].values
        y_pred_reg = np.array([p["predicted_regime_id"] for p in preds])
        y_true_ss = test_sorted["target_safety_stock"].values
        p10 = np.array([p["predicted_ss_p10"] for p in preds])
        p50 = np.array([p["predicted_ss_p50"] for p in preds])
        p90 = np.array([p["predicted_ss_p90"] for p in preds])

        return {
            "test_days": test_days,
            "total_predictions": len(test_sorted),
            "regime_accuracy": round(float(accuracy_score(y_true_reg, y_pred_reg)), 4),
            "regime_macro_f1": round(float(f1_score(y_true_reg, y_pred_reg, average="macro", zero_division=0)), 4),
            "safety_stock_mae": round(float(mean_absolute_error(y_true_ss, p50)), 4),
            "coverage_80pct": round(float(np.mean((y_true_ss >= p10) & (y_true_ss <= p90)) * 100.0), 2),
            "drift_alerts_count": len(drift_events),
            "sample_drift_events": drift_events[:5],
        }


def run_multi_scenario_benchmark(agent: InventoryAgent):
    df_raw = pd.read_csv("data/inventory_dataset.csv")
    df_feat = create_features(df_raw)

    scenarios = [
        {"Scenario": "Normal Steady-State", "date": "2025-10-10", "sku_id": "SKU_01"},
        {"Scenario": "Peak Volatility Spike", "date": "2025-10-28", "sku_id": "SKU_01"},
        {"Scenario": "Severe Supply+Demand Shock", "date": "2025-10-30", "sku_id": "SKU_02"},
        {"Scenario": "High-Value SKU Crunch", "date": "2025-10-31", "sku_id": "SKU_03"},
        {"Scenario": "Late-Season Stress", "date": "2025-12-09", "sku_id": "SKU_01"},
    ]

    rows = []
    for sc in scenarios:
        prop = agent.generate_inventory_proposal(df_feat, sc["date"], sc["sku_id"])
        opt = prop["milp_optimal_plan"]
        base = prop["static_baseline_plan"]
        rows.append({
            "Scenario": sc["Scenario"],
            "Date": sc["date"],
            "SKU": sc["sku_id"],
            "Static_Total_Cost": base["total_cost_usd"],
            "MILP_Total_Cost": opt["total_cost_usd"],
            "Cost_Savings_USD": prop["cost_savings_usd"],
            "Cost_Savings_Pct": prop["cost_savings_pct"],
            "Static_Service_Level_Pct": base["expected_service_level_pct"],
            "MILP_Service_Level_Pct": opt["expected_service_level_pct"],
            "MILP_Total_Reorder_Qty": opt["total_reorder_qty"],
            "Transshipments_Count": len(opt["transshipments"]),
        })

    df_opt = pd.DataFrame(rows)
    os.makedirs("reports/plots", exist_ok=True)
    df_opt.to_csv("reports/multi_warehouse_optimization_results.csv", index=False)
    print("\n=== Multi-Warehouse MILP Inventory Optimization Benchmark ===")
    print(
        df_opt[[
            "Scenario",
            "Static_Total_Cost",
            "MILP_Total_Cost",
            "Cost_Savings_Pct",
            "Static_Service_Level_Pct",
            "MILP_Service_Level_Pct",
        ]].to_string(index=False)
    )

    backtest = agent.run_rolling_backtest(df_feat, test_days=90)
    print("\n=== 90-Day Rolling Out-of-Time Backtest & Drift Audit ===")
    print(backtest)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    x = np.arange(len(df_opt))
    w = 0.35

    axes[0].bar(x - w / 2, df_opt["Static_Total_Cost"], w, label="Static (s, Q) Baseline", color="#ef4444", alpha=0.85)
    axes[0].bar(x + w / 2, df_opt["MILP_Total_Cost"], w, label="Dynamic Multi-Warehouse MILP", color="#10b981", alpha=0.90)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(df_opt["Scenario"], rotation=22, ha="right", fontsize=9)
    axes[0].set_ylabel("Total Inventory Cost ($)")
    axes[0].set_title("Total Inventory Cost (Holding + Ordering + Stockout)", fontweight="bold")
    axes[0].legend()

    axes[1].bar(x - w / 2, df_opt["Static_Service_Level_Pct"], w, label="Static (s, Q) Baseline", color="#f59e0b", alpha=0.85)
    axes[1].bar(x + w / 2, df_opt["MILP_Service_Level_Pct"], w, label="Dynamic Multi-Warehouse MILP", color="#3b82f6", alpha=0.90)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(df_opt["Scenario"], rotation=22, ha="right", fontsize=9)
    axes[1].set_ylabel("Expected Service Level (%)")
    axes[1].set_ylim(0, 108)
    axes[1].set_title("Service Level Protection Across Stress Scenarios", fontweight="bold")
    axes[1].legend()

    plt.suptitle("Inventory Agent: Dynamic Safety Stock & Multi-Warehouse MILP Optimization", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig("reports/plots/multi_warehouse_inventory_optimization.png", dpi=150, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    agent = InventoryAgent("InventoryAgent_Alpha")
    agent.train("data/inventory_dataset.csv")
    agent.save("models/inventory_agent")
    run_multi_scenario_benchmark(agent)
