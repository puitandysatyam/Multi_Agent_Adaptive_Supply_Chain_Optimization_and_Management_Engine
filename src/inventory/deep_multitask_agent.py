"""
Deep Multi-Task Neural Network (PyTorch) for Joint Inventory Health Regime Classification
and Probabilistic Safety Stock Quantile Forecasting (P10, P50, P90).

Architecture:
- Shared Residual MLP Trunk (BatchNorm + GELU + Dropout)
- Task Head 1: 3-Class Inventory Regime Classifier (CrossEntropyLoss with class weights)
- Task Head 2: Coupled Quantile Head (P10, P50, P90 via Pinball Loss + crossing penalty)
- Joint Loss = L_quantile + alpha * L_regime
- Chronological internal validation split for best-checkpoint selection
- Safe weights_only=True compatible checkpoint serialization

Outputs:
- models/deep_multitask/deep_inventory_net.pth
- reports/deep_multitask_metrics.csv
"""

import copy
import os
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    recall_score,
    roc_auc_score,
)

try:
    from src.features import create_features, prepare_train_test_split
except ImportError:
    from features import create_features, prepare_train_test_split


class DeepInventoryNet(nn.Module):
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
        # Task 1: 3-Class Inventory Regime Logits
        self.regime_head = nn.Linear(hidden_dim // 2, 3)
        # Task 2: Coupled Quantile Head (shared embedding + regime probabilities)
        self.quantile_head = nn.Sequential(
            nn.Linear(hidden_dim // 2 + 3, 32),
            nn.GELU(),
            nn.Linear(32, 3),  # P10, P50, P90
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.input_proj(x)
        h = self.act(h + self.res_block1(h))
        z = self.shared_out(h)
        regime_logits = self.regime_head(z)
        regime_probs = torch.softmax(regime_logits, dim=-1)
        q_in = torch.cat([z, regime_probs], dim=-1)
        quantiles = self.quantile_head(q_in)
        return regime_logits, quantiles


def pinball_loss_torch(
    y_true: torch.Tensor,
    preds: torch.Tensor,
    quantiles: Tuple[float, ...] = (0.10, 0.50, 0.90),
) -> torch.Tensor:
    losses = []
    for idx, q in enumerate(quantiles):
        err = y_true - preds[:, idx]
        losses.append(torch.mean(torch.maximum(q * err, (q - 1.0) * err)))
    cross_pen = torch.mean(
        torch.relu(preds[:, 0] - preds[:, 1]) + torch.relu(preds[:, 1] - preds[:, 2])
    )
    return torch.stack(losses).mean() + 0.5 * cross_pen


def _pinball_np(y_true: np.ndarray, y_pred: np.ndarray, q: float) -> float:
    diff = y_true - y_pred
    return float(np.mean(np.maximum(q * diff, (q - 1.0) * diff)))


class DeepInventoryPredictor:
    """Inference wrapper for loading and scoring saved DeepInventoryNet checkpoints."""

    def __init__(self, checkpoint_path: str = "models/deep_multitask/deep_inventory_net.pth"):
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"DeepInventoryNet checkpoint not found: {checkpoint_path}")
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        self.feature_cols: List[str] = list(ckpt["feature_cols"])
        self.mean = np.asarray(ckpt["scaler_mean"], dtype=np.float32)
        self.scale = np.where(np.asarray(ckpt["scaler_scale"], dtype=np.float32) == 0.0, 1.0, np.asarray(ckpt["scaler_scale"], dtype=np.float32))
        cfg = ckpt.get("model_config", {"hidden_dim": 128, "dropout": 0.15})
        self.model = DeepInventoryNet(
            input_dim=int(ckpt["input_dim"]),
            hidden_dim=int(cfg["hidden_dim"]),
            dropout=float(cfg["dropout"]),
        )
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()

    def predict_batch(self, df_rows: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        X = df_rows[self.feature_cols].values.astype(np.float32)
        X_scaled = (X - self.mean) / self.scale
        with torch.no_grad():
            logits, q_preds = self.model(torch.tensor(X_scaled, dtype=torch.float32))
            probs = torch.softmax(logits, dim=-1).numpy()
            q_np = np.maximum(5.0, q_preds.numpy())
        p10 = q_np[:, 0]
        p50 = np.maximum(p10, q_np[:, 1])
        p90 = np.maximum(p50, q_np[:, 2])
        return probs, p10, p50, p90


def train_and_evaluate(
    epochs: int = 60,
    batch_size: int = 128,
    lr: float = 1.5e-3,
    val_days: int = 60,
) -> Dict[str, float]:
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df_raw = pd.read_csv("data/inventory_dataset.csv")
    df_feat = create_features(df_raw)
    train_full_df, test_df, feature_cols = prepare_train_test_split(df_feat, test_days=90)

    # Chronological validation split strictly inside train_full_df (never touches test_df)
    val_cutoff = train_full_df["date"].max() - pd.Timedelta(days=val_days)
    tr_df = train_full_df[train_full_df["date"] <= val_cutoff].copy().reset_index(drop=True)
    va_df = train_full_df[train_full_df["date"] > val_cutoff].copy().reset_index(drop=True)

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(tr_df[feature_cols].values)
    X_va = scaler.transform(va_df[feature_cols].values)
    X_te = scaler.transform(test_df[feature_cols].values)

    y_tr_reg = tr_df["inventory_regime"].values.astype(np.int64)
    y_tr_ss = tr_df["target_safety_stock"].values.astype(np.float32)

    y_va_reg = va_df["inventory_regime"].values.astype(np.int64)
    y_va_ss = va_df["target_safety_stock"].values.astype(np.float32)

    y_te_reg = test_df["inventory_regime"].values.astype(np.int64)
    y_te_ss = test_df["target_safety_stock"].values.astype(np.float32)

    counts = np.bincount(y_tr_reg, minlength=3).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    weights = torch.tensor(len(y_tr_reg) / (3.0 * counts), dtype=torch.float32, device=device)

    train_ds = TensorDataset(
        torch.tensor(X_tr, dtype=torch.float32),
        torch.tensor(y_tr_reg, dtype=torch.long),
        torch.tensor(y_tr_ss, dtype=torch.float32),
    )
    drop_last = len(train_ds) > batch_size and (len(train_ds) % batch_size == 1)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=drop_last)

    hidden_dim = 128
    dropout = 0.15
    model = DeepInventoryNet(input_dim=X_tr.shape[1], hidden_dim=hidden_dim, dropout=dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    ce_loss_fn = nn.CrossEntropyLoss(weight=weights)

    X_va_t = torch.tensor(X_va, dtype=torch.float32, device=device)
    y_va_reg_t = torch.tensor(y_va_reg, dtype=torch.long, device=device)
    y_va_ss_t = torch.tensor(y_va_ss, dtype=torch.float32, device=device)

    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())

    for _ in range(epochs):
        model.train()
        for xb, yb_reg, yb_ss in train_loader:
            xb, yb_reg, yb_ss = xb.to(device), yb_reg.to(device), yb_ss.to(device)
            optimizer.zero_grad()
            logits, q_preds = model(xb)
            loss_cls = ce_loss_fn(logits, yb_reg)
            loss_q = pinball_loss_torch(yb_ss, q_preds)
            loss = loss_q + 5.0 * loss_cls
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            va_logits, va_q = model(X_va_t)
            va_loss = float((pinball_loss_torch(y_va_ss_t, va_q) + 5.0 * ce_loss_fn(va_logits, y_va_reg_t)).item())
        if va_loss < best_val_loss:
            best_val_loss = va_loss
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        X_te_t = torch.tensor(X_te, dtype=torch.float32, device=device)
        logits_te, q_te = model(X_te_t)
        probs_te = torch.softmax(logits_te, dim=-1).cpu().numpy()
        pred_reg = np.argmax(probs_te, axis=-1)
        q_np = np.maximum(5.0, q_te.cpu().numpy())

    p10 = q_np[:, 0]
    p50 = np.maximum(p10, q_np[:, 1])
    p90 = np.maximum(p50, q_np[:, 2])

    mae = mean_absolute_error(y_te_ss, p50)
    rmse = float(np.sqrt(mean_squared_error(y_te_ss, p50)))
    smape_val = float(100.0 * np.mean(2.0 * np.abs(p50 - y_te_ss) / (np.abs(y_te_ss) + np.abs(p50) + 1e-8)))
    cov80 = float(np.mean((y_te_ss >= p10) & (y_te_ss <= p90)) * 100.0)
    acc = accuracy_score(y_te_reg, pred_reg)
    macro_f1 = f1_score(y_te_reg, pred_reg, average="macro", zero_division=0)
    crit_recall = recall_score(y_te_reg == 2, pred_reg == 2, zero_division=0)
    y_te_bin = label_binarize(y_te_reg, classes=[0, 1, 2])
    macro_roc_auc = roc_auc_score(y_te_bin, probs_te, average="macro", multi_class="ovr")

    os.makedirs("models/deep_multitask", exist_ok=True)
    torch.save({
        "model_state_dict": model.state_dict(),
        "input_dim": int(X_tr.shape[1]),
        "model_config": {"hidden_dim": hidden_dim, "dropout": dropout},
        "feature_cols": list(feature_cols),
        "scaler_mean": [float(v) for v in scaler.mean_],
        "scaler_scale": [float(v) for v in scaler.scale_],
    }, "models/deep_multitask/deep_inventory_net.pth")

    metrics = {
        "Model": "DeepInventoryNet (PyTorch Multi-Task)",
        "Regime_Accuracy": round(float(acc), 4),
        "Regime_Macro_F1": round(float(macro_f1), 4),
        "Critical_Stockout_Recall": round(float(crit_recall), 4),
        "Macro_ROC_AUC": round(float(macro_roc_auc), 4),
        "SafetyStock_MAE_Units": round(float(mae), 4),
        "SafetyStock_RMSE_Units": round(float(rmse), 4),
        "SafetyStock_sMAPE_Pct": round(float(smape_val), 4),
        "Pinball_P10": round(_pinball_np(y_te_ss, p10, 0.10), 4),
        "Pinball_P50": round(_pinball_np(y_te_ss, p50, 0.50), 4),
        "Pinball_P90": round(_pinball_np(y_te_ss, p90, 0.90), 4),
        "Coverage_80Pct": round(float(cov80), 2),
    }

    os.makedirs("reports", exist_ok=True)
    df_m = pd.DataFrame([metrics])
    df_m.to_csv("reports/deep_multitask_metrics.csv", index=False)
    print("=== DeepInventoryNet (PyTorch) Evaluation ===")
    print(df_m.to_string(index=False))
    return metrics


if __name__ == "__main__":
    train_and_evaluate()
