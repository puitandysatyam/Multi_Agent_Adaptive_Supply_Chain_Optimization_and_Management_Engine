"""
Deep Multi-Task Neural Network (PyTorch) for Joint Supplier Delay Regime Classification
and Probabilistic Lead-Time Quantile Forecasting (P10, P50, P90).

Architecture:
- Shared Residual MLP Trunk (BatchNorm + GELU + Dropout)
- Task Head 1: 3-Class Delay Regime Classifier (CrossEntropyLoss with class weights)
- Task Head 2: Probabilistic Quantile Head (P10, P50, P90 via Pinball Loss)
- Joint Loss = L_quantile + alpha * L_regime

Outputs:
- models/deep_multitask/deep_procurement_net.pth
- reports/deep_multitask_metrics.csv
"""

import os
import sys

_SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

PROJECT_ROOT = os.path.abspath(os.path.join(_SRC_DIR, ".."))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
)

from features import create_features, prepare_train_test_split


class DeepProcurementNet(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 128, dropout: float = 0.15):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
        )
        self.res_block1 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
        )
        self.act = nn.GELU()
        self.shared_out = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
        )
        # Task 1: 3-Class Delay Regime Logits
        self.regime_head = nn.Linear(hidden_dim // 2, 3)
        # Task 2: Coupled Quantile Head (receives shared embedding + regime probabilities)
        self.quantile_head = nn.Sequential(
            nn.Linear(hidden_dim // 2 + 3, 32),
            nn.GELU(),
            nn.Linear(32, 3),  # P10, P50, P90
        )

    def forward(self, x):
        h = self.input_proj(x)
        h = self.act(h + self.res_block1(h))
        z = self.shared_out(h)
        regime_logits = self.regime_head(z)
        regime_probs = torch.softmax(regime_logits, dim=-1)
        q_in = torch.cat([z, regime_probs], dim=-1)
        quantiles = self.quantile_head(q_in)
        return regime_logits, quantiles


def pinball_loss_torch(y_true: torch.Tensor, preds: torch.Tensor, quantiles=(0.10, 0.50, 0.90)):
    losses = []
    for idx, q in enumerate(quantiles):
        err = y_true - preds[:, idx]
        losses.append(torch.mean(torch.maximum(q * err, (q - 1.0) * err)))
    # Monotonicity penalty to prevent quantile crossing
    cross_pen = torch.mean(torch.relu(preds[:, 0] - preds[:, 1]) + torch.relu(preds[:, 1] - preds[:, 2]))
    return sum(losses) / len(losses) + 0.5 * cross_pen


def train_and_evaluate(epochs: int = 45, batch_size: int = 128, lr: float = 1.5e-3):
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_path = "data/procurement_dataset.csv"
    if not os.path.exists(data_path):
        data_path = os.path.join(PROJECT_ROOT, "data", "procurement_dataset.csv")

    df_raw = pd.read_csv(data_path)
    df_feat = create_features(df_raw)
    train_df, test_df, feature_cols = prepare_train_test_split(df_feat, test_days=90)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(train_df[feature_cols].values)
    X_test = scaler.transform(test_df[feature_cols].values)

    y_tr_reg = train_df["delay_regime"].values.astype(np.int64)
    y_tr_lt = train_df["actual_lead_time"].values.astype(np.float32)

    y_te_reg = test_df["delay_regime"].values.astype(np.int64)
    y_te_lt = test_df["actual_lead_time"].values.astype(np.float32)

    # Inverse-frequency class weights for imbalanced severe disruptions
    counts = np.bincount(y_tr_reg)
    weights = torch.tensor(len(y_tr_reg) / (3.0 * counts), dtype=torch.float32, device=device)

    train_ds = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_tr_reg, dtype=torch.long),
        torch.tensor(y_tr_lt, dtype=torch.float32),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    model = DeepProcurementNet(input_dim=X_train.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    ce_loss_fn = nn.CrossEntropyLoss(weight=weights)

    model.train()
    for ep in range(epochs):
        for xb, yb_reg, yb_lt in train_loader:
            xb, yb_reg, yb_lt = xb.to(device), yb_reg.to(device), yb_lt.to(device)
            optimizer.zero_grad()
            logits, q_preds = model(xb)
            loss_cls = ce_loss_fn(logits, yb_reg)
            loss_q = pinball_loss_torch(yb_lt, q_preds)
            loss = loss_q + 0.65 * loss_cls
            loss.backward()
            optimizer.step()
        scheduler.step()

    model.eval()
    with torch.no_grad():
        X_te_t = torch.tensor(X_test, dtype=torch.float32, device=device)
        logits_te, q_te = model(X_te_t)
        pred_reg = torch.argmax(logits_te, dim=-1).cpu().numpy()
        q_np = np.maximum(1.0, q_te.cpu().numpy())

    p10 = q_np[:, 0]
    p50 = np.maximum(p10, q_np[:, 1])
    p90 = np.maximum(p50, q_np[:, 2])

    mae = mean_absolute_error(y_te_lt, p50)
    rmse = float(np.sqrt(mean_squared_error(y_te_lt, p50)))
    smape_val = float(100.0 * np.mean(2.0 * np.abs(p50 - y_te_lt) / (np.abs(y_te_lt) + np.abs(p50) + 1e-8)))
    cov80 = float(np.mean((y_te_lt >= p10) & (y_te_lt <= p90)) * 100.0)
    acc = accuracy_score(y_te_reg, pred_reg)
    macro_f1 = f1_score(y_te_reg, pred_reg, average="macro")

    model_dir = os.path.join(PROJECT_ROOT, "models", "deep_multitask")
    os.makedirs(model_dir, exist_ok=True)
    torch.save({
        "model_state_dict": model.state_dict(),
        "input_dim": X_train.shape[1],
        "feature_cols": feature_cols,
        "scaler_mean": scaler.mean_,
        "scaler_scale": scaler.scale_,
    }, os.path.join(model_dir, "deep_procurement_net.pth"))

    reports_dir = os.path.join(PROJECT_ROOT, "reports")
    os.makedirs(reports_dir, exist_ok=True)
    df_m = pd.DataFrame([{
        "Model": "DeepProcurementNet (PyTorch Multi-Task)",
        "Regime_Accuracy": round(acc, 4),
        "Regime_Macro_F1": round(macro_f1, 4),
        "LeadTime_MAE_Days": round(mae, 4),
        "LeadTime_RMSE_Days": round(rmse, 4),
        "LeadTime_sMAPE_Pct": round(smape_val, 4),
        "Coverage_80Pct": round(cov80, 2),
    }])
    df_m.to_csv(os.path.join(reports_dir, "deep_multitask_metrics.csv"), index=False)
    print("=== DeepProcurementNet (PyTorch) Evaluation ===")
    print(df_m.to_string(index=False))


if __name__ == "__main__":
    train_and_evaluate()
