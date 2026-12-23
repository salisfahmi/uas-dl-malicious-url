"""End-to-end training and evaluation CLI for all 4 experiments."""

import argparse
import json
import os
import random
import time
from datetime import datetime, timezone
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
import tensorflow as tf

from src.data import (
    build_char_vocab,
    compute_balanced_class_weights,
    encode_urls,
    load_and_prepare_data,
)
from src.evaluate import (
    compute_classification_metrics,
    export_error_analysis,
    plot_class_distribution,
    plot_confusion_matrices,
    plot_loss_curves,
    plot_single_confusion_matrix,
    plot_tradeoff_comparison,
)
from src.models import (
    build_baseline_tfidf_logreg,
    build_proposed_conv1d_bigru,
    build_variation_1_no_conv1d_bigru,
    build_variation_2_pure_cnn_2xconv1d,
    compile_model,
    extract_architecture_table,
)


def set_deterministic_seed(seed: int) -> None:
    """Set Python, NumPy, and TensorFlow random seeds."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def train_keras_experiment(
    model: tf.keras.Model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    class_weights: Dict[int, float] | None,
    config: Dict[str, Any],
) -> Tuple[tf.keras.Model, Dict[str, Any], float, float]:
    """Train a compiled Keras model with EarlyStopping and measure exact runtime."""
    t_cfg = config["training"]
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=int(t_cfg["early_stopping_patience"]),
            restore_best_weights=True,
            verbose=1,
        )
    ]

    t0 = time.perf_counter()
    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=int(t_cfg["epochs"]),
        batch_size=int(t_cfg["batch_size"]),
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1,
    )
    elapsed = time.perf_counter() - t0
    epochs_ran = len(history.history["loss"])
    avg_sec_per_epoch = elapsed / max(epochs_ran, 1)
    return model, history.history, elapsed, avg_sec_per_epoch


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run UAS Deep Learning Malicious URL experiments."
    )
    parser.add_argument("--data", required=True, help="Path to malicious_phish.csv")
    parser.add_argument(
        "--config",
        default="configs/experiment_config.json",
        help="Path to experiment_config.json",
    )
    parser.add_argument(
        "--output-dir",
        default=".",
        help="Root directory for saving results/ and artifacts/",
    )
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = json.load(f)

    seed = int(config["seed"])
    set_deterministic_seed(seed)

    results_dir = os.path.join(args.output_dir, "results")
    figures_dir = os.path.join(results_dir, "figures")
    artifacts_dir = os.path.join(args.output_dir, "artifacts")
    os.makedirs(figures_dir, exist_ok=True)
    os.makedirs(artifacts_dir, exist_ok=True)

    # 1. Data Preparation
    data = load_and_prepare_data(args.data, config)
    class_names = data["class_names"]
    num_classes = len(class_names)

    char2idx = build_char_vocab(data["train_urls"])
    vocab_size = len(char2idx)
    max_len = int(config["max_len"])

    X_train = encode_urls(data["train_urls"], char2idx, max_len=max_len)
    X_val = encode_urls(data["val_urls"], char2idx, max_len=max_len)
    X_test = encode_urls(data["test_urls"], char2idx, max_len=max_len)

    y_train, y_val, y_test = data["y_train"], data["y_val"], data["y_test"]
    class_weights = (
        compute_balanced_class_weights(y_train)
        if config["training"].get("use_class_weight", True)
        else None
    )

    plot_class_distribution(
        data["stats"]["raw_counts"],
        data["stats"]["dedup_counts"],
        data["stats"]["split_counts"],
        os.path.join(figures_dir, "class_distribution.png"),
    )

    results_rows = []
    histories: Dict[str, Dict[str, Any]] = {}
    cms: Dict[str, np.ndarray] = {}
    arch_md_sections = []

    # 2. Experiment 1: Baseline (TF-IDF + Logistic Regression)
    baseline = build_baseline_tfidf_logreg(config)
    t0 = time.perf_counter()
    baseline.fit(data["train_urls"], y_train)
    base_time = time.perf_counter() - t0
    base_pred = baseline.predict(data["test_urls"])
    base_metrics = compute_classification_metrics(y_test, base_pred, class_names)
    cms["Baseline (TF-IDF + LogReg)"] = base_metrics["confusion_matrix"]
    results_rows.append(
        {
            "Model": "Baseline (TF-IDF + LogReg)",
            "Macro-F1": base_metrics["macro_f1"],
            "Macro-Precision": base_metrics["macro_precision"],
            "Macro-Recall": base_metrics["macro_recall"],
            "Accuracy": base_metrics["accuracy"],
            "Total Params": 0,
            "Trainable Params": 0,
            "Epochs": 1,
            "Train Time (s)": round(base_time, 2),
            "Sec/Epoch": round(base_time, 2),
            **{f"F1_{c}": base_metrics["per_class_f1"][c] for c in class_names},
        }
    )

    # 3. Deep Learning Experiments (Proposed, Variation 1, Variation 2)
    dl_specs = [
        ("Proposed (Conv1D + BiGRU + Dense)", build_proposed_conv1d_bigru),
        ("Variation 1 (No Conv1D: BiGRU + Dense)", build_variation_1_no_conv1d_bigru),
        ("Variation 2 (Pure CNN: 2xConv1D + Dense)", build_variation_2_pure_cnn_2xconv1d),
    ]

    lr = float(config["training"]["learning_rate"])
    proposed_proba = None
    proposed_pred = None

    for display_name, builder_fn in dl_specs:
        set_deterministic_seed(seed)
        model = builder_fn(vocab_size, num_classes, config)
        compile_model(model, learning_rate=lr)

        arch_df = extract_architecture_table(model)
        arch_md_sections.append(f"### {display_name}\n\n{arch_df.to_markdown(index=False)}\n")
        if display_name.startswith("Proposed"):
            arch_df.to_csv(os.path.join(results_dir, "proposed_architecture.csv"), index=False)

        model, hist, elapsed, sec_per_epoch = train_keras_experiment(
            model, X_train, y_train, X_val, y_val, class_weights, config
        )
        histories[display_name] = hist

        y_proba = model.predict(X_test, batch_size=int(config["training"]["batch_size"]), verbose=0)
        y_pred = np.argmax(y_proba, axis=1)
        metrics = compute_classification_metrics(y_test, y_pred, class_names)
        cms[display_name] = metrics["confusion_matrix"]

        trainable_params = int(
            sum(tf.keras.backend.count_params(w) for w in model.trainable_weights)
        )
        total_params = int(model.count_params())

        results_rows.append(
            {
                "Model": display_name,
                "Macro-F1": metrics["macro_f1"],
                "Macro-Precision": metrics["macro_precision"],
                "Macro-Recall": metrics["macro_recall"],
                "Accuracy": metrics["accuracy"],
                "Total Params": total_params,
                "Trainable Params": trainable_params,
                "Epochs": len(hist["loss"]),
                "Train Time (s)": round(elapsed, 2),
                "Sec/Epoch": round(sec_per_epoch, 2),
                **{f"F1_{c}": metrics["per_class_f1"][c] for c in class_names},
            }
        )

        if display_name.startswith("Proposed"):
            proposed_proba = y_proba
            proposed_pred = y_pred
            model.save(os.path.join(artifacts_dir, "proposed_conv1d_bigru.keras"))
            plot_single_confusion_matrix(
                metrics["confusion_matrix"],
                class_names,
                "Confusion Matrix — Proposed (Conv1D + BiGRU + Dense)",
                os.path.join(figures_dir, "confusion_matrix_proposed.png"),
            )

    # 4. Save Tables, Figures, Error Analysis & Metadata
    results_df = pd.DataFrame(results_rows)
    results_df.to_csv(os.path.join(results_dir, "comparison_table.csv"), index=False)
    with open(os.path.join(results_dir, "comparison_table.md"), "w", encoding="utf-8") as f:
        f.write(results_df.to_markdown(index=False))

    with open(os.path.join(results_dir, "architecture_tables.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(arch_md_sections))

    plot_loss_curves(histories, os.path.join(figures_dir, "loss_curves.png"))
    plot_confusion_matrices(cms, class_names, os.path.join(figures_dir, "confusion_matrices_all.png"))
    plot_tradeoff_comparison(results_df, os.path.join(figures_dir, "tradeoff_comparison.png"))

    if proposed_proba is not None and proposed_pred is not None:
        export_error_analysis(
            data["test_urls"],
            y_test,
            proposed_pred,
            proposed_proba,
            class_names,
            os.path.join(results_dir, "error_analysis_proposed.csv"),
            top_n=30,
        )

    with open(os.path.join(artifacts_dir, "char_vocab.json"), "w", encoding="utf-8") as f:
        json.dump(char2idx, f, ensure_ascii=False, indent=2)
    with open(os.path.join(artifacts_dir, "label_mapping.json"), "w", encoding="utf-8") as f:
        json.dump(data["label2idx"], f, ensure_ascii=False, indent=2)

    gpus = [gpu.name for gpu in tf.config.list_physical_devices("GPU")]
    metadata = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "tensorflow_version": tf.__version__,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "gpus": gpus,
        "vocab_size": vocab_size,
        "dataset_stats": data["stats"],
    }
    with open(os.path.join(results_dir, "run_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("All experiments completed successfully.")
    print(results_df.to_string(index=False))


if __name__ == "__main__":
    main()
