"""
Benchmark Suite for Supplier Delay Classification (Binary & 3-Class Delay Regimes).
Evaluates:
- Logistic Regression (Linear Baseline)
- Random Forest Classifier (Bagging Ensemble)
- Gradient Boosting Classifier (Boosted Trees)
- HistGradientBoosting Classifier (Fast Histogram-based GBDT)
- Multi-Layer Perceptron (MLP Neural Classifier)

Outputs:
- reports/classification_metrics.csv (Binary Delayed vs On-Time)
- reports/classification_metrics_multiclass.csv (3-Class: On-Time, Moderate Delay, Severe Disruption)
- reports/plots/confusion_matrices.png
- reports/plots/roc_curves.png
- reports/plots/multiclass_confusion_matrices.png
- reports/plots/pr_curves_multiclass.png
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
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
)
from sklearn.neural_network import MLPClassifier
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

from features import create_features, prepare_train_test_split

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", palette="muted")


def get_models(multiclass: bool = False):
    return {
        "LogisticRegression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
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


def run_binary_benchmark(X_train, y_train, X_test, y_test):
    models = get_models(multiclass=False)
    results = []
    cms = {}
    roc_data = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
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
        cms[name] = confusion_matrix(y_test, y_pred)
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_data[name] = (fpr, tpr, roc_auc_score(y_test, y_prob))

    reports_dir = os.path.join(PROJECT_ROOT, "reports")
    plots_dir = os.path.join(reports_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    df_res = pd.DataFrame(results).sort_values("F1_Score", ascending=False)
    df_res.to_csv(os.path.join(reports_dir, "classification_metrics.csv"), index=False)

    # Plot binary confusion matrices
    fig, axes = plt.subplots(1, len(cms), figsize=(18, 3.6))
    for ax, (name, cm) in zip(axes, cms.items()):
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                    xticklabels=["On-Time", "Delayed"], yticklabels=["On-Time", "Delayed"])
        ax.set_title(name, fontsize=10, fontweight="bold")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    plt.suptitle("Binary Supplier Delay Prediction — Confusion Matrices (90-Day Test Set)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "confusion_matrices.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # Plot ROC curves
    plt.figure(figsize=(8, 6))
    for name, (fpr, tpr, auc_val) in roc_data.items():
        plt.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {auc_val:.4f})")
    plt.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves — Binary Supplier Delay Classification", fontweight="bold")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "roc_curves.png"), dpi=150, bbox_inches="tight")
    plt.close()

    return df_res


def run_multiclass_benchmark(X_train, y_train, X_test, y_test):
    models = get_models(multiclass=True)
    class_names = ["On-Time", "Moderate Delay", "Severe Disruption"]
    y_test_bin = label_binarize(y_test, classes=[0, 1, 2])

    results = []
    cms = {}
    best_probs = None
    best_name = None
    best_f1 = -1.0

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)

        macro_f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
        macro_pr_auc = average_precision_score(y_test_bin, y_prob, average="macro")
        macro_roc_auc = roc_auc_score(y_test_bin, y_prob, average="macro", multi_class="ovr")
        severe_recall = recall_score(y_test == 2, y_pred == 2, zero_division=0)

        results.append({
            "Model": name,
            "Accuracy": round(accuracy_score(y_test, y_pred), 4),
            "Macro_Precision": round(precision_score(y_test, y_pred, average="macro", zero_division=0), 4),
            "Macro_Recall": round(recall_score(y_test, y_pred, average="macro", zero_division=0), 4),
            "Macro_F1": round(macro_f1, 4),
            "Severe_Disruption_Recall": round(severe_recall, 4),
            "Macro_ROC_AUC": round(macro_roc_auc, 4),
            "Macro_PR_AUC": round(macro_pr_auc, 4),
        })
        cms[name] = confusion_matrix(y_test, y_pred)
        if macro_f1 > best_f1:
            best_f1 = macro_f1
            best_probs = y_prob
            best_name = name

    df_res = pd.DataFrame(results).sort_values("Macro_F1", ascending=False)
    reports_dir = os.path.join(PROJECT_ROOT, "reports")
    plots_dir = os.path.join(reports_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)
    df_res.to_csv(os.path.join(reports_dir, "classification_metrics_multiclass.csv"), index=False)

    # Plot multiclass confusion matrices
    fig, axes = plt.subplots(1, len(cms), figsize=(20, 4.0))
    short_labels = ["On-Time", "Mod.", "Severe"]
    for ax, (name, cm) in zip(axes, cms.items()):
        sns.heatmap(cm, annot=True, fmt="d", cmap="YlGnBu", cbar=False, ax=ax,
                    xticklabels=short_labels, yticklabels=short_labels)
        ax.set_title(name, fontsize=10, fontweight="bold")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    plt.suptitle("3-Class Supplier Delay Regime — Confusion Matrices (90-Day Test Set)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "multiclass_confusion_matrices.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # Plot Precision-Recall curves for best model across 3 classes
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
    plt.savefig(os.path.join(plots_dir, "pr_curves_multiclass.png"), dpi=150, bbox_inches="tight")
    plt.close()

    return df_res


def main():
    reports_dir = os.path.join(PROJECT_ROOT, "reports")
    plots_dir = os.path.join(reports_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    data_path = "data/procurement_dataset.csv"
    if not os.path.exists(data_path):
        data_path = os.path.join(PROJECT_ROOT, "data", "procurement_dataset.csv")

    df_raw = pd.read_csv(data_path)
    df_feat = create_features(df_raw)
    train_df, test_df, feature_cols = prepare_train_test_split(df_feat, test_days=90)

    X_train = train_df[feature_cols].values
    X_test = test_df[feature_cols].values

    print("=== Binary Delay Classification Benchmark ===")
    bin_res = run_binary_benchmark(X_train, train_df["is_delayed"].values, X_test, test_df["is_delayed"].values)
    print(bin_res.to_string(index=False))

    print("\n=== 3-Class Delay Regime Classification Benchmark ===")
    mc_res = run_multiclass_benchmark(X_train, train_df["delay_regime"].values, X_test, test_df["delay_regime"].values)
    print(mc_res.to_string(index=False))


if __name__ == "__main__":
    main()
