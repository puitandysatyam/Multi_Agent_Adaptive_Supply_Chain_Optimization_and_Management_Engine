"""
Procurement Agent Module for Adaptive Multi-Agent Supply Chain Optimization.
Joint Multi-Task Supplier Delay Predictor + Multi-Supplier MILP Cost Optimizer.

Key Capabilities:
1. 3-Class Supplier Delay Regime Detection (0: On-Time, 1: Moderate Delay, 2: Severe Disruption)
2. Coupled Multi-Task Lead-Time Quantile Forecasting (P10, P50, P90 conditioned on delay regime probabilities)
3. Risk-Aware Multi-Supplier Cost Optimization (MILP via scipy.optimize.milp)
4. Demand Agent Proposal Ingestion (seamless interface with DemandAgent outputs)
5. Online Concept Drift Detection via Statistical Hoeffding Bound
6. Model Persistence (save/load via joblib)
7. Rich Multi-Factor Procurement Proposal Generation for Inventory & Coordinator Agents
"""

import os
import sys
import tempfile

# Route matplotlib config/cache to temp dir to avoid sandbox permission errors
os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), ".matplotlib"))

# Ensure src directory is on sys.path for direct script execution
_SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

PROJECT_ROOT = os.path.abspath(os.path.join(_SRC_DIR, ".."))

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Any, List, Optional
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import KFold

from features import create_features, prepare_train_test_split
from cost_optimizer import MultiSupplierCostOptimizer

sns.set_theme(style="whitegrid", palette="muted")


class ProcurementAgent:
    def __init__(self, agent_id: str = "ProcurementAgent_Alpha"):
        self.agent_id = agent_id
        self.is_trained = False

        # Joint Multi-Task Models
        self.classifier = None
        self.regressor_p10 = None
        self.regressor_p50 = None
        self.regressor_p90 = None
        self.regressor_l2 = None

        self.feature_cols: List[str] = []
        self.class_names = ["On-Time", "Moderate Delay", "Severe Disruption"]

        # Multi-Supplier MILP Optimizer
        self.optimizer = MultiSupplierCostOptimizer(
            delay_penalty_per_unit_day=1.85,
            severe_risk_weight=0.35,
            max_single_supplier_share=0.70,
        )

        # Hoeffding drift monitoring buffer
        self.recent_errors: List[float] = []
        self.drift_window_size: int = 30

    def train(self, data_path: str = "data/procurement_dataset.csv"):
        """Trains the coupled Multi-Task Supplier Delay & Lead-Time Engine."""
        if not os.path.exists(data_path):
            alt_path = os.path.join(PROJECT_ROOT, data_path)
            if os.path.exists(alt_path):
                data_path = alt_path
        print(f"[{self.agent_id}] Training Joint Multi-Task Procurement Models on '{data_path}'...")
        df_raw = pd.read_csv(data_path)
        df_feat = create_features(df_raw)
        train_df, _, feature_cols = prepare_train_test_split(df_feat, test_days=90)

        self.feature_cols = feature_cols
        X_train = train_df[feature_cols].values
        y_train_lt = train_df["actual_lead_time"].values
        y_train_regime = train_df["delay_regime"].values

        # Out-of-fold regime probabilities for leakage-free coupling
        kf = KFold(n_splits=5, shuffle=True, random_state=42)
        oof_probs = np.zeros((len(X_train), 3))
        for tr_idx, va_idx in kf.split(X_train):
            fold_clf = HistGradientBoostingClassifier(
                max_iter=180, max_depth=6, learning_rate=0.07, class_weight="balanced", random_state=42
            )
            fold_clf.fit(X_train[tr_idx], y_train_regime[tr_idx])
            oof_probs[va_idx] = fold_clf.predict_proba(X_train[va_idx])

        # 1. Final 3-Class Delay Regime Classifier
        self.classifier = HistGradientBoostingClassifier(
            max_iter=180, max_depth=6, learning_rate=0.07, class_weight="balanced", random_state=42
        )
        self.classifier.fit(X_train, y_train_regime)

        X_train_coupled = np.hstack([X_train, oof_probs])

        # 2. Coupled Quantile Regressors (P10, P50, P90) + L2 Mean
        self.regressor_p10 = HistGradientBoostingRegressor(
            loss="quantile", quantile=0.10, max_iter=180, max_depth=6, learning_rate=0.07, random_state=42
        ).fit(X_train_coupled, y_train_lt)

        self.regressor_p50 = HistGradientBoostingRegressor(
            loss="quantile", quantile=0.50, max_iter=180, max_depth=6, learning_rate=0.07, random_state=42
        ).fit(X_train_coupled, y_train_lt)

        self.regressor_p90 = HistGradientBoostingRegressor(
            loss="quantile", quantile=0.90, max_iter=180, max_depth=6, learning_rate=0.07, random_state=42
        ).fit(X_train_coupled, y_train_lt)

        self.regressor_l2 = HistGradientBoostingRegressor(
            max_iter=180, max_depth=6, learning_rate=0.07, random_state=42
        ).fit(X_train_coupled, y_train_lt)

        self.is_trained = True
        print(
            f"[{self.agent_id}] Trained successfully on {len(X_train)} samples "
            f"({len(feature_cols)} base features + 3 delay regime probabilities)."
        )

    def save(self, model_dir: str = "models/procurement_agent"):
        if not self.is_trained:
            raise RuntimeError("Agent must be trained before saving.")
        if not os.path.isabs(model_dir):
            model_dir = os.path.join(PROJECT_ROOT, model_dir)
        os.makedirs(model_dir, exist_ok=True)
        bundle = {
            "agent_id": self.agent_id,
            "feature_cols": self.feature_cols,
            "classifier": self.classifier,
            "regressor_p10": self.regressor_p10,
            "regressor_p50": self.regressor_p50,
            "regressor_p90": self.regressor_p90,
            "regressor_l2": self.regressor_l2,
            "class_names": self.class_names,
        }
        path = os.path.join(model_dir, "procurement_agent_models.joblib")
        joblib.dump(bundle, path)
        print(f"[{self.agent_id}] Model bundle saved -> {path}")

    def load(self, model_dir: str = "models/procurement_agent"):
        path = os.path.join(model_dir, "procurement_agent_models.joblib")
        if not os.path.exists(path):
            alt_path = os.path.join(PROJECT_ROOT, model_dir, "procurement_agent_models.joblib")
            if os.path.exists(alt_path):
                path = alt_path
            else:
                raise FileNotFoundError(f"Saved model bundle not found at: {path}")
        bundle = joblib.load(path)
        self.agent_id = bundle["agent_id"]
        self.feature_cols = bundle["feature_cols"]
        self.classifier = bundle["classifier"]
        self.regressor_p10 = bundle["regressor_p10"]
        self.regressor_p50 = bundle["regressor_p50"]
        self.regressor_p90 = bundle["regressor_p90"]
        self.regressor_l2 = bundle["regressor_l2"]
        self.class_names = bundle["class_names"]
        self.is_trained = True

    def predict_supplier_delay(self, row_features: pd.DataFrame) -> Dict[str, Any]:
        """Predicts delay regime probabilities and P10/P50/P90 lead-time distribution."""
        if not self.is_trained:
            raise RuntimeError("Agent is not trained.")
        X = row_features[self.feature_cols].values
        probs = self.classifier.predict_proba(X)
        regime_idx = int(np.argmax(probs[0]))

        X_coupled = np.hstack([X, probs])
        p10 = max(1.0, float(self.regressor_p10.predict(X_coupled)[0]))
        p50 = max(p10, float(self.regressor_p50.predict(X_coupled)[0]))
        p90 = max(p50, float(self.regressor_p90.predict(X_coupled)[0]))
        promised_lt = float(row_features["promised_lead_time"].iloc[0])

        return {
            "predicted_regime_id": regime_idx,
            "predicted_regime_label": self.class_names[regime_idx],
            "prob_ontime": round(float(probs[0][0]), 4),
            "prob_moderate_delay": round(float(probs[0][1]), 4),
            "prob_severe_disruption": round(float(probs[0][2]), 4),
            "promised_lead_time": promised_lt,
            "predicted_lt_p10": round(p10, 2),
            "predicted_lt_p50": round(p50, 2),
            "predicted_lt_p90": round(p90, 2),
            "predicted_delay_days": round(max(0.0, p50 - promised_lt), 2),
            "uncertainty_band_days": round(p90 - p10, 2),
        }

    def check_concept_drift(self, actual_lt: float, predicted_lt_p50: float, confidence_delta: float = 0.05) -> Dict[str, Any]:
        """Online Hoeffding-bound concept drift detector for lead-time prediction errors."""
        abs_err = abs(actual_lt - predicted_lt_p50)
        self.recent_errors.append(abs_err)
        if len(self.recent_errors) < self.drift_window_size:
            return {"drift_detected": False, "samples": len(self.recent_errors)}

        window = self.recent_errors[-self.drift_window_size:]
        half = self.drift_window_size // 2
        mean_prev = float(np.mean(window[:half]))
        mean_curr = float(np.mean(window[half:]))
        err_range = max(window) - min(window) + 1e-6
        epsilon = err_range * np.sqrt(np.log(1.0 / confidence_delta) / (2.0 * half))
        drift = (mean_curr - mean_prev) > epsilon
        return {
            "drift_detected": bool(drift),
            "mean_prev_error": round(mean_prev, 3),
            "mean_curr_error": round(mean_curr, 3),
            "hoeffding_threshold": round(float(epsilon), 3),
        }

    def generate_procurement_proposal(
        self,
        df_feat: pd.DataFrame,
        target_date: str,
        sku_id: str,
        required_qty: float,
        demand_regime: str = "Normal",
    ) -> Dict[str, Any]:
        """
        Ingests Demand Agent requirement (sku_id, required_qty, demand_regime),
        evaluates all available suppliers via ML Delay Predictor, and runs
        Multi-Supplier MILP Cost Optimization.
        """
        subset = df_feat[(df_feat["date"] == pd.to_datetime(target_date)) & (df_feat["sku_id"] == sku_id)]
        if subset.empty:
            raise ValueError(f"No supplier state found for {sku_id} on {target_date}")

        quotes = []
        supplier_risk_cards = []
        for _, row in subset.iterrows():
            row_df = pd.DataFrame([row])
            pred = self.predict_supplier_delay(row_df)
            quote = {
                "supplier_id": row["supplier_id"],
                "unit_cost": float(row["unit_cost"]),
                "fixed_order_cost": float(row["fixed_order_cost"]),
                "capacity": float(row["supplier_capacity"]),
                "moq": float(row["moq"]),
                "predicted_delay_days": pred["predicted_delay_days"],
                "prob_severe_delay": pred["prob_severe_disruption"],
                "predicted_lt_p50": pred["predicted_lt_p50"],
                "predicted_lt_p90": pred["predicted_lt_p90"],
            }
            quotes.append(quote)
            supplier_risk_cards.append({"supplier_id": row["supplier_id"], **pred})

        # Tighten diversification cap during Demand Surge or Supply Shock
        enforce_div = True
        opt_plan = self.optimizer.optimize_allocation(required_qty, quotes, enforce_diversification=enforce_div)
        baseline_plan = self.optimizer.baseline_cheapest_single_or_greedy(required_qty, quotes)

        savings = baseline_plan["total_risk_adjusted_cost"] - opt_plan["total_risk_adjusted_cost"]
        savings_pct = 100.0 * savings / max(baseline_plan["total_risk_adjusted_cost"], 1e-6)

        return {
            "agent_id": self.agent_id,
            "date": target_date,
            "sku_id": sku_id,
            "demand_regime_input": demand_regime,
            "required_qty": required_qty,
            "supplier_delay_predictions": supplier_risk_cards,
            "milp_optimal_plan": opt_plan,
            "naive_cheapest_baseline": baseline_plan,
            "risk_adjusted_savings_usd": round(savings, 2),
            "risk_adjusted_savings_pct": round(savings_pct, 2),
        }


def run_multi_scenario_benchmark(agent: ProcurementAgent):
    data_path = "data/procurement_dataset.csv"
    if not os.path.exists(data_path):
        data_path = os.path.join(PROJECT_ROOT, "data", "procurement_dataset.csv")
    df_raw = pd.read_csv(data_path)
    df_feat = create_features(df_raw)

    # Pick representative test-period dates (Normal, Moderate Weather Delay, Severe Port Disruption, Demand Surge)
    scenarios = [
        {"Scenario": "Normal Steady-State", "date": "2025-10-10", "sku_id": "SKU_01", "req_qty": 320, "demand_regime": "Normal"},
        {"Scenario": "Demand Surge (+50%)", "date": "2025-10-18", "sku_id": "SKU_01", "req_qty": 520, "demand_regime": "Surge"},
        {"Scenario": "Severe Port Disruption", "date": "2025-11-02", "sku_id": "SKU_01", "req_qty": 380, "demand_regime": "Normal"},
        {"Scenario": "Dual Shock (Surge + Port)", "date": "2025-11-03", "sku_id": "SKU_02", "req_qty": 450, "demand_regime": "Surge"},
        {"Scenario": "Weather Bottleneck", "date": "2025-12-10", "sku_id": "SKU_03", "req_qty": 260, "demand_regime": "Normal"},
    ]

    rows = []
    for sc in scenarios:
        prop = agent.generate_procurement_proposal(
            df_feat, sc["date"], sc["sku_id"], sc["req_qty"], sc["demand_regime"]
        )
        opt = prop["milp_optimal_plan"]
        base = prop["naive_cheapest_baseline"]
        alloc_str = ", ".join([f"{a['supplier_id'].replace('Supplier_', '')}:{int(a['allocated_qty'])}" for a in opt["allocations"]])
        rows.append({
            "Scenario": sc["Scenario"],
            "Date": sc["date"],
            "SKU": sc["sku_id"],
            "Required_Qty": sc["req_qty"],
            "Naive_RiskAdj_Cost": base["total_risk_adjusted_cost"],
            "MILP_RiskAdj_Cost": opt["total_risk_adjusted_cost"],
            "MILP_Direct_Cost": opt["total_direct_cost"],
            "Cost_Savings_USD": prop["risk_adjusted_savings_usd"],
            "Cost_Savings_Pct": prop["risk_adjusted_savings_pct"],
            "Naive_Expected_LT": base["weighted_expected_lead_time"],
            "MILP_Expected_LT": opt["weighted_expected_lead_time"],
            "LT_Reduction_Days": round(base["weighted_expected_lead_time"] - opt["weighted_expected_lead_time"], 2),
            "MILP_Suppliers_Used": opt["num_suppliers_used"],
            "Allocation_Split": alloc_str,
        })

    df_opt = pd.DataFrame(rows)
    reports_dir = os.path.join(PROJECT_ROOT, "reports")
    plots_dir = os.path.join(reports_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)
    df_opt.to_csv(os.path.join(reports_dir, "multi_supplier_optimization_results.csv"), index=False)
    print("\n=== Multi-Supplier MILP Cost Optimization Benchmark ===")
    print(df_opt[["Scenario", "Naive_RiskAdj_Cost", "MILP_RiskAdj_Cost", "Cost_Savings_Pct", "Naive_Expected_LT", "MILP_Expected_LT", "Allocation_Split"]].to_string(index=False))

    # Plot comparison
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    x = np.arange(len(df_opt))
    w = 0.35

    axes[0].bar(x - w / 2, df_opt["Naive_RiskAdj_Cost"], w, label="Naive Cheapest-Unit", color="#ef4444", alpha=0.85)
    axes[0].bar(x + w / 2, df_opt["MILP_RiskAdj_Cost"], w, label="Risk-Aware Multi-Supplier MILP", color="#10b981", alpha=0.90)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(df_opt["Scenario"], rotation=22, ha="right", fontsize=9)
    axes[0].set_ylabel("Total Risk-Adjusted Cost ($)")
    axes[0].set_title("Total Risk-Adjusted Procurement Cost Comparison", fontweight="bold")
    axes[0].legend()

    axes[1].bar(x - w / 2, df_opt["Naive_Expected_LT"], w, label="Naive Cheapest-Unit", color="#f59e0b", alpha=0.85)
    axes[1].bar(x + w / 2, df_opt["MILP_Expected_LT"], w, label="Risk-Aware Multi-Supplier MILP", color="#3b82f6", alpha=0.90)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(df_opt["Scenario"], rotation=22, ha="right", fontsize=9)
    axes[1].set_ylabel("Weighted Expected Lead Time (Days)")
    axes[1].set_title("Expected Delivery Lead Time Reduction", fontweight="bold")
    axes[1].legend()

    plt.suptitle("Procurement Agent: Multi-Supplier Cost & Delay-Risk Optimization Across Scenarios", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "multi_supplier_cost_optimization.png"), dpi=150, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    agent = ProcurementAgent("ProcurementAgent_Alpha")
    agent.train("data/procurement_dataset.csv")
    agent.save("models/procurement_agent")
    run_multi_scenario_benchmark(agent)
