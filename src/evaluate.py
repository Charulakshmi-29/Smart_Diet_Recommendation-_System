"""
evaluate.py
-----------
Evaluation utilities:
  - Computes all 6 required metrics (Accuracy, Precision, Recall, F1, Jaccard)
  - Generates 4 required plots:
      1. Training & Validation Loss curve
      2. Training & Validation Accuracy curve
      3. Training & Validation Jaccard Index curve
      4. Confusion Matrix heatmap
  - Prints comparative performance table (MLP vs XGBoost vs SVM)
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, jaccard_score, confusion_matrix,
)

DIET_CLASSES = ["Balanced Diet", "Weight-Loss Diet", "High-Protein Diet", "Low-Carbohydrate Diet"]
PALETTE = ["#4C9BE8", "#F4845F", "#63C074", "#B57BEE"]


# ── Metrics ──────────────────────────────────────────────────────────────────
def compute_metrics(y_true, y_pred, y_pred_proba=None, label="Model") -> dict:
    """Compute all 6 required evaluation metrics."""
    metrics = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision (Macro)": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "Recall (Macro)": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "F1-Score (Macro)": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "Jaccard Index": jaccard_score(y_true, y_pred, average="macro", zero_division=0),
    }
    return metrics


def print_metrics_table(model_metrics: dict):
    """Print a comparative table of metrics for multiple models."""
    print("\n" + "=" * 72)
    print(f"{'Metric':<25}", end="")
    for model_name in model_metrics:
        print(f"{model_name:>15}", end="")
    print()
    print("-" * 72)

    metric_names = list(next(iter(model_metrics.values())).keys())
    for mname in metric_names:
        print(f"{mname:<25}", end="")
        for model_name, metrics in model_metrics.items():
            val = metrics.get(mname, float("nan"))
            print(f"{val:>15.4f}", end="")
        print()
    print("=" * 72 + "\n")


# ── Plot: Training Curves ────────────────────────────────────────────────────
def plot_training_curves(history, train_jaccard: list, val_jaccard: list, output_dir: str):
    """
    Generate and save 3 separate training curve plots:
      1. Loss curve
      2. Accuracy curve
      3. Jaccard Index curve
    """
    sns.set_theme(style="darkgrid", font_scale=1.1)
    epochs = range(1, len(history.history["loss"]) + 1)

    # ── 1. Loss Curve ──────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(epochs, history.history["loss"], color="#4C9BE8", label="Training Loss", linewidth=2)
    ax.plot(epochs, history.history["val_loss"], color="#F4845F", label="Validation Loss", linewidth=2, linestyle="--")
    ax.set_xlabel("Epoch", fontsize=13)
    ax.set_ylabel("Categorical Cross-Entropy Loss", fontsize=13)
    ax.set_title("Training & Validation Loss Curve", fontsize=15, fontweight="bold")
    ax.legend(fontsize=12)
    ax.fill_between(epochs, history.history["loss"], history.history["val_loss"], alpha=0.08, color="#4C9BE8")
    plt.tight_layout()
    loss_path = os.path.join(output_dir, "loss_curve.png")
    plt.savefig(loss_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[[OK]] Loss curve saved -> {loss_path}")

    # ── 2. Accuracy Curve ──────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(epochs, history.history["accuracy"], color="#63C074", label="Training Accuracy", linewidth=2)
    ax.plot(epochs, history.history["val_accuracy"], color="#B57BEE", label="Validation Accuracy", linewidth=2, linestyle="--")
    ax.set_xlabel("Epoch", fontsize=13)
    ax.set_ylabel("Accuracy", fontsize=13)
    ax.set_title("Training & Validation Accuracy Curve", fontsize=15, fontweight="bold")
    ax.legend(fontsize=12)
    ax.set_ylim([0, 1.05])
    plt.tight_layout()
    acc_path = os.path.join(output_dir, "accuracy_curve.png")
    plt.savefig(acc_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[[OK]] Accuracy curve saved -> {acc_path}")

    # ── 3. Jaccard Index Curve ─────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(epochs, train_jaccard, color="#F4845F", label="Training Jaccard", linewidth=2)
    ax.plot(epochs, val_jaccard, color="#4C9BE8", label="Validation Jaccard", linewidth=2, linestyle="--")
    ax.set_xlabel("Epoch", fontsize=13)
    ax.set_ylabel("Jaccard Index (Macro)", fontsize=13)
    ax.set_title("Training & Validation Jaccard Index Curve", fontsize=15, fontweight="bold")
    ax.legend(fontsize=12)
    ax.set_ylim([0, 1.05])
    plt.tight_layout()
    jac_path = os.path.join(output_dir, "jaccard_curve.png")
    plt.savefig(jac_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[[OK]] Jaccard curve saved -> {jac_path}")


# ── Plot: Confusion Matrix ────────────────────────────────────────────────────
def plot_confusion_matrix(y_true, y_pred, class_names, output_dir: str):
    """Generate and save a styled confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred)
    cm_normalized = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    short_names = ["Balanced", "Weight-Loss", "High-Protein", "Low-Carb"]
    tick_labels = short_names[:len(class_names)]

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Raw counts
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=tick_labels, yticklabels=tick_labels,
        ax=axes[0], linewidths=0.5, linecolor="white",
        annot_kws={"size": 14, "weight": "bold"},
    )
    axes[0].set_title("Confusion Matrix (Counts)", fontsize=14, fontweight="bold")
    axes[0].set_xlabel("Predicted Label", fontsize=12)
    axes[0].set_ylabel("True Label", fontsize=12)
    axes[0].tick_params(axis="both", labelsize=10)

    # Normalized
    sns.heatmap(
        cm_normalized, annot=True, fmt=".2f", cmap="Purples",
        xticklabels=tick_labels, yticklabels=tick_labels,
        ax=axes[1], linewidths=0.5, linecolor="white",
        annot_kws={"size": 14, "weight": "bold"},
        vmin=0, vmax=1,
    )
    axes[1].set_title("Confusion Matrix (Normalized)", fontsize=14, fontweight="bold")
    axes[1].set_xlabel("Predicted Label", fontsize=12)
    axes[1].set_ylabel("True Label", fontsize=12)
    axes[1].tick_params(axis="both", labelsize=10)

    plt.suptitle("MLP Diet Recommendation — Test Set Confusion Matrix", fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()
    cm_path = os.path.join(output_dir, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[[OK]] Confusion matrix saved -> {cm_path}")


# ── Plot: Comparative Performance Bar Chart ───────────────────────────────────
def plot_comparative_table(model_metrics: dict, output_dir: str):
    """Generate a bar chart comparing model performances."""
    metric_keys = ["Accuracy", "Precision (Macro)", "Recall (Macro)", "F1-Score (Macro)", "Jaccard Index"]
    model_names = list(model_metrics.keys())

    x = np.arange(len(metric_keys))
    width = 0.22
    colors = ["#4C9BE8", "#F4845F", "#63C074", "#B57BEE"]

    fig, ax = plt.subplots(figsize=(14, 6))
    for i, (name, metrics) in enumerate(model_metrics.items()):
        vals = [metrics.get(k, 0) for k in metric_keys]
        bars = ax.bar(x + i * width, vals, width, label=name, color=colors[i % len(colors)], alpha=0.85)
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.005,
                f"{val:.3f}", ha="center", va="bottom", fontsize=8, fontweight="bold"
            )

    short_metric_labels = ["Accuracy", "Precision", "Recall", "F1-Score", "Jaccard"]
    ax.set_xticks(x + width * (len(model_names) - 1) / 2)
    ax.set_xticklabels(short_metric_labels, fontsize=12)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score", fontsize=13)
    ax.set_title("Comparative Model Performance (Test Set)", fontsize=15, fontweight="bold")
    ax.legend(fontsize=11)
    ax.yaxis.grid(True, linestyle="--", alpha=0.7)
    ax.set_axisbelow(True)

    plt.tight_layout()
    comp_path = os.path.join(output_dir, "comparative_performance.png")
    plt.savefig(comp_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[[OK]] Comparative plot saved -> {comp_path}")
