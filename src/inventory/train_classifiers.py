"""
Benchmark Suite for Inventory Stockout Risk Classification (Binary & 3-Class Regimes).
Evaluates:
- Logistic Regression (Linear Baseline)
- Random Forest Classifier (Bagging Ensemble)
- Gradient Boosting Classifier (Boosted Trees)
- HistGradientBoosting Classifier (Fast Histogram-based GBDT)
- Multi-Layer Perceptron (MLP Neural Classifier)

Outputs:
- reports/classification_metrics.csv (Binary Stockout Risk vs Healthy)
- reports/classification_metrics_multiclass.csv (3-Class: Healthy, Low Stock, Critical Stockout)
- reports/plots/confusion_matrices.png
- reports/plots/roc_curves.png
- reports/plots/multiclass_confusion_matrices.png
- reports/plots/pr_curves_multiclass.png
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
)
from sklearn.neural_network import MLPClassifier
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    roc_curve,
    precision_recall_curve,
)

try:
    from src.features import create_features, prepare_train_test_split
except ImportError:
    from features import create_features, prepare_train_test_split

sns.set_theme(style="whitegrid", palette="muted")


def get_models():
    return {
        "LogisticRegression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1500, class_weight="balanced", random_state=42)),
        ]),
        "RandomForest": RandomForestClassifier(
            n_estimators=180, max_depth=10, class_weight="balanced", random_state=42, n_jobs=-1
        ),
        "GradientBoosting": GradientBoostingClassifier(
            n_estimators=150, max_depth=4, learning_rate=0.07, random_state=42
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=180, max_depth=6, learning_rate=0.07, class_weight="balanced", random_state=42
        ),
        "MLP_Classifier": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, early_stopping=True, random_state=42)),
        ]),
    }


def _fit_model(name: str, model, X_train: np.ndarray, y_train: np.ndarray):
    if name == "GradientBoosting":
        sw = compute_sample_weight("balanced", y_train)
        model.fit(X_train, y_train, sample_weight=sw)
    else:
        model.fit(X_train, y_train)
    return model


def run_binary_benchmark(X_train, y_train, X_test, y_test):
    models = get_models()
    results = []
    cms = {}
    roc_data = {}

    for name, model in models.items():
        _fit_model(name, model, X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        results.append({
            "Model": name,
            "Accuracy": round(accuracy_score(y_test, y_pred), 4),
            "Precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
            "Recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
            "F1_Score": round(f1_score(y_test, y_pred, zero_division=0), 4),
            "ROC_AUC": round(roc_auc_score(y_test, y_prob), 4),
            "PR_AUC": round(average_precision_score(y_test, y_prob), 4),
        })
        cms[name] = confusion_matrix(y_test, y_pred, labels=[0, 1])
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_data[name] = (fpr, tpr, roc_auc_score(y_test, y_prob))

    df_res = pd.DataFrame(results).sort_values("F1_Score", ascending=False)
    df_res.to_csv("reports/classification_metrics.csv", index=False)

    fig, axes = plt.subplots(1, len(cms), figsize=(18, 3.6))
    for ax, (name, cm) in zip(axes, cms.items()):
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
            xticklabels=["Healthy", "At-Risk"], yticklabels=["Healthy", "At-Risk"],
        )
        ax.set_title(name, fontsize=10, fontweight="bold")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    plt.suptitle("Binary Inventory Stockout Risk — Confusion Matrices (90-Day Test Set)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig("reports/plots/confusion_matrices.png", dpi=150, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(8, 6))
    for name, (fpr, tpr, auc_val) in roc_data.items():
        plt.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {auc_val:.4f})")
    plt.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves — Binary Inventory Stockout Risk Classification", fontweight="bold")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig("reports/plots/roc_curves.png", dpi=150, bbox_inches="tight")
    plt.close()

    return df_res


def run_multiclass_benchmark(X_train, y_train, X_test, y_test):
    models = get_models()
    class_names = ["Healthy", "Low Stock", "Critical Stockout"]
    y_test_bin = label_binarize(y_test, classes=[0, 1, 2])

    results = []
    cms = {}
    best_probs = None
    best_name = None
    best_f1 = -1.0

    for name, model in models.items():
        _fit_model(name, model, X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)

        macro_f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
        macro_pr_auc = average_precision_score(y_test_bin, y_prob, average="macro")
        macro_roc_auc = roc_auc_score(y_test_bin, y_prob, average="macro", multi_class="ovr")
        critical_recall = recall_score(y_test == 2, y_pred == 2, zero_division=0)

        results.append({
            "Model": name,
            "Accuracy": round(accuracy_score(y_test, y_pred), 4),
            "Macro_Precision": round(precision_score(y_test, y_pred, average="macro", zero_division=0), 4),
            "Macro_Recall": round(recall_score(y_test, y_pred, average="macro", zero_division=0), 4),
            "Macro_F1": round(macro_f1, 4),
            "Critical_Stockout_Recall": round(critical_recall, 4),
            "Macro_ROC_AUC": round(macro_roc_auc, 4),
            "Macro_PR_AUC": round(macro_pr_auc, 4),
        })
        cms[name] = confusion_matrix(y_test, y_pred, labels=[0, 1, 2])
        if macro_f1 > best_f1:
            best_f1 = macro_f1
            best_probs = y_prob
            best_name = name

    df_res = pd.DataFrame(results).sort_values("Macro_F1", ascending=False)
    df_res.to_csv("reports/classification_metrics_multiclass.csv", index=False)

    fig, axes = plt.subplots(1, len(cms), figsize=(20, 4.0))
    short_labels = ["Healthy", "Low", "Critical"]
    for ax, (name, cm) in zip(axes, cms.items()):
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="YlGnBu", cbar=False, ax=ax,
            xticklabels=short_labels, yticklabels=short_labels,
        )
        ax.set_title(name, fontsize=10, fontweight="bold")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    plt.suptitle("3-Class Inventory Health Regime — Confusion Matrices (90-Day Test Set)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig("reports/plots/multiclass_confusion_matrices.png", dpi=150, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(8, 6))
    colors = ["#2b8cbe", "#fdae61", "#d7191c"]
    for i, (cls_name, col) in enumerate(zip(class_names, colors)):
        prec, rec, _ = precision_recall_curve(y_test_bin[:, i], best_probs[:, i])
        ap = average_precision_score(y_test_bin[:, i], best_probs[:, i])
        plt.plot(rec, prec, lw=2.2, color=col, label=f"{cls_name} (AP = {ap:.4f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"Multiclass Precision-Recall Curves — Best Model ({best_name})", fontweight="bold")
    plt.legend(loc="lower left")
    plt.tight_layout()
    plt.savefig("reports/plots/pr_curves_multiclass.png", dpi=150, bbox_inches="tight")
    plt.close()

    return df_res


def main():
    os.makedirs("reports/plots", exist_ok=True)
    df_raw = pd.read_csv("data/inventory_dataset.csv")
    df_feat = create_features(df_raw)
    train_df, test_df, feature_cols = prepare_train_test_split(df_feat, test_days=90)

    X_train = train_df[feature_cols].values
    X_test = test_df[feature_cols].values

    print(f"Leakage-free feature count: {len(feature_cols)} | Train: {len(train_df)} | Test: {len(test_df)}")
    print("=== Binary Stockout Risk Classification Benchmark ===")
    bin_res = run_binary_benchmark(X_train, train_df["is_stockout_risk"].values, X_test, test_df["is_stockout_risk"].values)
    print(bin_res.to_string(index=False))

    print("\n=== 3-Class Inventory Regime Classification Benchmark ===")
    mc_res = run_multiclass_benchmark(X_train, train_df["inventory_regime"].values, X_test, test_df["inventory_regime"].values)
    print(mc_res.to_string(index=False))


if __name__ == "__main__":
    main()
