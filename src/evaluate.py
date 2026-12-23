"""Evaluation metrics, publication-quality plots (300 DPI), and error analysis export."""

import re
from typing import Any, Dict, List
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
) -> Dict[str, Any]:
    """Compute Macro-F1, Macro-Precision, Macro-Recall, Accuracy, per-class F1, and CM."""
    per_class_f1_vals = f1_score(y_true, y_pred, average=None, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_precision": float(
            precision_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "macro_recall": float(
            recall_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "per_class_f1": {
            cls: float(val) for cls, val in zip(class_names, per_class_f1_vals)
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred),
    }


def plot_class_distribution(
    raw_counts: Dict[str, int],
    dedup_counts: Dict[str, int],
    split_counts: Dict[str, Dict[str, int]],
    save_path: str,
) -> None:
    """Plot class distributions before/after deduplication and across splits."""
    classes = sorted(dedup_counts.keys())
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=300)

    x = np.arange(len(classes))
    width = 0.35
    axes[0].bar(x - width / 2, [raw_counts.get(c, 0) for c in classes], width, label="Raw")
    axes[0].bar(
        x + width / 2, [dedup_counts.get(c, 0) for c in classes], width, label="Deduplicated"
    )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(classes)
    axes[0].set_ylabel("URL Count")
    axes[0].set_title("Dataset Class Distribution (Raw vs Deduplicated)")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.3)

    w2 = 0.25
    for idx, split_name in enumerate(["train", "val", "test"]):
        counts = [split_counts[split_name].get(c, 0) for c in classes]
        axes[1].bar(x + (idx - 1) * w2, counts, w2, label=split_name.capitalize())
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(classes)
    axes[1].set_ylabel("URL Count")
    axes[1].set_title("Stratified Split Distribution (70 / 15 / 15)")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_loss_curves(
    histories_dict: Dict[str, Dict[str, List[float]]],
    save_path: str,
) -> None:
    """Plot train and validation loss curves for all deep learning models."""
    n_models = len(histories_dict)
    fig, axes = plt.subplots(1, n_models, figsize=(5 * n_models, 4), dpi=300)
    if n_models == 1:
        axes = [axes]

    for ax, (model_name, hist) in zip(axes, histories_dict.items()):
        epochs = np.arange(1, len(hist["loss"]) + 1)
        ax.plot(epochs, hist["loss"], marker="o", markersize=3, label="Train Loss")
        ax.plot(epochs, hist["val_loss"], marker="s", markersize=3, label="Val Loss")
        best_epoch = int(np.argmin(hist["val_loss"])) + 1
        ax.axvline(best_epoch, color="gray", linestyle="--", alpha=0.7, label=f"Best Epoch ({best_epoch})")
        ax.set_title(model_name)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Sparse Categorical Crossentropy")
        ax.legend()
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_single_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str],
    title: str,
    save_path: str,
) -> None:
    """Plot a single confusion matrix at 300 DPI."""
    fig, ax = plt.subplots(figsize=(6, 5), dpi=300)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
    )
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrices(
    cms_dict: Dict[str, np.ndarray],
    class_names: List[str],
    save_path: str,
) -> None:
    """Plot all model confusion matrices in a 2x2 grid."""
    n = len(cms_dict)
    ncols = 2
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(11, 4.5 * nrows), dpi=300)
    axes_flat = np.array(axes).ravel()

    for ax, (name, cm) in zip(axes_flat, cms_dict.items()):
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=class_names,
            yticklabels=class_names,
            ax=ax,
        )
        ax.set_title(name)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")

    for ax in axes_flat[n:]:
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_tradeoff_comparison(results_df: pd.DataFrame, save_path: str) -> None:
    """Plot Macro-F1 vs Training Time and Parameter Count across models."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=300)

    axes[0].scatter(results_df["Train Time (s)"], results_df["Macro-F1"], s=110)
    for _, row in results_df.iterrows():
        axes[0].annotate(
            row["Model"],
            (row["Train Time (s)"], row["Macro-F1"]),
            textcoords="offset points",
            xytext=(5, 5),
            fontsize=8,
        )
    axes[0].set_xlabel("Training Time (seconds)")
    axes[0].set_ylabel("Macro-F1")
    axes[0].set_title("Macro-F1 vs Training Time")
    axes[0].grid(alpha=0.3)

    dl_df = results_df[results_df["Trainable Params"] > 0]
    axes[1].bar(dl_df["Model"], dl_df["Trainable Params"])
    axes[1].set_ylabel("Trainable Parameters")
    axes[1].set_title("Trainable Parameters (Deep Learning Models)")
    axes[1].tick_params(axis="x", rotation=15)
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def export_error_analysis(
    test_urls: List[str],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
    class_names: List[str],
    save_csv_path: str,
    top_n: int = 30,
) -> pd.DataFrame:
    """Export top misclassified URLs with lexical stats and confidence scores."""
    ip_pattern = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
    mis_indices = np.where(y_true != y_pred)[0]

    records: List[Dict[str, Any]] = []
    for idx in mis_indices:
        url = test_urls[idx]
        t_idx = int(y_true[idx])
        p_idx = int(y_pred[idx])
        records.append(
            {
                "test_index": int(idx),
                "url": url,
                "true_label": class_names[t_idx],
                "pred_label": class_names[p_idx],
                "pred_confidence": float(y_proba[idx, p_idx]),
                "true_class_prob": float(y_proba[idx, t_idx]),
                "url_length": len(url),
                "num_dots": url.count("."),
                "num_slashes": url.count("/"),
                "num_digits": sum(ch.isdigit() for ch in url),
                "has_ip": bool(ip_pattern.search(url)),
                "has_https": url.lower().startswith("https://"),
            }
        )

    df_errors = pd.DataFrame(records)
    if not df_errors.empty:
        df_errors = df_errors.sort_values(by="pred_confidence", ascending=False).head(top_n)
    df_errors.to_csv(save_csv_path, index=False)
    return df_errors
