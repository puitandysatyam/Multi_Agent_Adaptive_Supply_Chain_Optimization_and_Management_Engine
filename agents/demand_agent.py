"""Demand Agent: wraps the Stage-4 Demand Agent logic in a BaseAgent subclass.

Brain 1 (regime classification) + Brain 2 (LightGBM quantile forecast) are
reused unchanged from step4_agent_loop.py. Only the presentation layer
(observe -> analyze -> propose) is adapted to the shared agent contract.
"""

import os
import joblib
import numpy as np
import pandas as pd

from agents.base_agent import BaseAgent

FEATURE_COLS = ["lag_1", "lag_7", "lag_14", "roll_mean_7", "roll_std_7",
                "roll_mean_14", "roll_std_14", "dow_sin", "dow_cos", "regime_z"]
QUANTILES = (0.1, 0.5, 0.9)


def classify_regime(z):
    if pd.isna(z):
        return "Normal"
    if z >= 1.0:
        return "Surge"
    if z <= -1.0:
        return "Slump"
    return "Normal"


def load_features(path):
    df = pd.read_csv(path)
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    return df


def load_models(model_dir):
    models = {}
    for q in QUANTILES:
        models[q] = joblib.load(os.path.join(model_dir, f"lgbm_q{int(q * 100)}.joblib"))
    return models


class DemandAgent(BaseAgent):
    def __init__(self, agent_id="demand_agent", model_dir="models",
                 features_path="data/processed/features.csv"):
        super().__init__(agent_id=agent_id)
        self.model_dir = model_dir
        self.features_path = features_path
        self.models = load_models(model_dir)
        self.features_df = load_features(features_path)
        # observed state
        self._date = None
        self._sku_id = None
        self._feature_row = None
        # analysis results
        self._regime = None
        self._P10 = None
        self._P50 = None
        self._P90 = None

    def observe(self, sim_state):
        super().observe(sim_state)
        self._date = sim_state.get("date")
        self._sku_id = sim_state.get("sku_id")
        # Use feature_row from sim_state if provided (simulation loop passes it)
        feature_row = sim_state.get("feature_row")
        if feature_row is not None:
            if isinstance(feature_row, pd.Series):
                self._feature_row = feature_row
            else:
                self._feature_row = pd.Series(feature_row)
            return
        # load feature row for sku+date from features.csv
        df = self.features_df
        date = pd.to_datetime(self._date)
        mask = (df["StockCode"] == self._sku_id) & (df["InvoiceDate"] == date)
        matches = df[mask]
        if len(matches) == 0:
            # fall back to latest available for sku
            sub = df[df["StockCode"] == self._sku_id].sort_values("InvoiceDate")
            self._feature_row = sub.iloc[-1] if len(sub) else None
        else:
            self._feature_row = matches.iloc[0]

    def analyze(self):
        row = self._feature_row
        if row is None:
            self._regime = "Normal"
            self._P10 = self._P50 = self._P90 = 0.0
            return
        X = pd.DataFrame([row[FEATURE_COLS].to_dict()])
        self._regime = classify_regime(row["regime_z"])
        self._P10 = float(self.models[0.1].predict(X)[0])
        self._P50 = float(self.models[0.5].predict(X)[0])
        self._P90 = float(self.models[0.9].predict(X)[0])

    def propose(self):
        regime = self._regime or "Normal"
        P10 = round(self._P10 or 0.0, 2)
        P50 = round(self._P50 or 0.0, 2)
        P90 = round(self._P90 or 0.0, 2)
        delta_P = round(P90 - P50, 2)
        required_qty = P90 if regime == "Surge" else P50
        confidence = 0.8 if regime != "Normal" else 0.7
        priority = "high" if regime == "Surge" else "normal"
        payload = {
            "regime": regime,
            "P10": P10,
            "P50": P50,
            "P90": P90,
            "delta_P": delta_P,
            "required_qty": required_qty,
            "demand_regime": regime,
            "sku": self._sku_id,
            "date": self._date,
        }
        return self.build_proposal(
            sku_id=self._sku_id,
            proposal_type="demand_forecast",
            payload=payload,
            confidence=confidence,
            priority=priority,
        )

    def run_day(self, sku, date):
        """Backward-compat helper returning the payload dict like before."""
        sim = {"date": date, "sku_id": sku}
        self.observe(sim)
        self.analyze()
        prop = self.propose()
        payload = prop["payload"]
        # match old shape keys
        return {
            "sku": payload.get("sku", sku),
            "date": str(pd.to_datetime(payload.get("date", date)).date()) if payload.get("date") else str(date),
            "regime": payload["regime"],
            "P10": payload["P10"],
            "P50": payload["P50"],
            "P90": payload["P90"],
            "delta_P": payload["delta_P"],
        }
