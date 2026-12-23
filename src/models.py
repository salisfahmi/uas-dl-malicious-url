"""Model builders (baseline + 3 TensorFlow/Keras architectures) and table extraction."""

from typing import Any, Dict, List
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


def build_baseline_tfidf_logreg(config: Dict[str, Any]) -> Pipeline:
    """Build baseline TF-IDF (char n-gram 3-5) + balanced Logistic Regression pipeline."""
    base_cfg = config["baseline"]
    seed = int(config["seed"])
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    analyzer="char",
                    ngram_range=tuple(base_cfg["ngram_range"]),
                    max_features=int(base_cfg["max_features"]),
                    sublinear_tf=True,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=int(base_cfg["max_iter"]),
                    class_weight="balanced",
                    random_state=seed,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def build_proposed_conv1d_bigru(
    vocab_size: int,
    num_classes: int,
    config: Dict[str, Any],
) -> tf.keras.Model:
    """Build Proposed Model: Embedding -> Conv1D -> MaxPool -> BiGRU -> Dense -> Dropout -> Output.

    Contains 3 trainable hidden layers (Conv1D, BiGRU, Dense) from 3 distinct layer types,
    excluding Input, Output, Embedding, MaxPooling1D, and Dropout.
    """
    m_cfg = config["model"]
    max_len = int(config["max_len"])

    inputs = layers.Input(shape=(max_len,), dtype="int32", name="url_char_input")
    x = layers.Embedding(
        input_dim=vocab_size,
        output_dim=int(m_cfg["embedding_dim"]),
        name="char_embedding",
    )(inputs)
    x = layers.Conv1D(
        filters=int(m_cfg["conv_filters"]),
        kernel_size=int(m_cfg["conv_kernel_size"]),
        padding="same",
        activation="relu",
        name="conv1d_local_ngram",
    )(x)
    x = layers.MaxPooling1D(pool_size=2, name="maxpool_1d")(x)
    x = layers.Bidirectional(
        layers.GRU(int(m_cfg["gru_units"]), name="gru_seq"),
        name="bigru_sequence",
    )(x)
    x = layers.Dense(
        int(m_cfg["dense_units"]),
        activation="relu",
        name="dense_fusion",
    )(x)
    x = layers.Dropout(float(m_cfg["dropout_rate"]), name="dropout_reg")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="output_softmax")(x)

    return models.Model(inputs=inputs, outputs=outputs, name="proposed_conv1d_bigru")


def build_variation_1_no_conv1d_bigru(
    vocab_size: int,
    num_classes: int,
    config: Dict[str, Any],
) -> tf.keras.Model:
    """Build Variation 1 (Ablation): Embedding -> BiGRU -> Dense -> Dropout -> Output."""
    m_cfg = config["model"]
    max_len = int(config["max_len"])

    inputs = layers.Input(shape=(max_len,), dtype="int32", name="url_char_input")
    x = layers.Embedding(
        input_dim=vocab_size,
        output_dim=int(m_cfg["embedding_dim"]),
        name="char_embedding",
    )(inputs)
    x = layers.Bidirectional(
        layers.GRU(int(m_cfg["gru_units"]), name="gru_seq"),
        name="bigru_sequence",
    )(x)
    x = layers.Dense(
        int(m_cfg["dense_units"]),
        activation="relu",
        name="dense_fusion",
    )(x)
    x = layers.Dropout(float(m_cfg["dropout_rate"]), name="dropout_reg")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="output_softmax")(x)

    return models.Model(inputs=inputs, outputs=outputs, name="variation_1_no_conv1d_bigru")


def build_variation_2_pure_cnn_2xconv1d(
    vocab_size: int,
    num_classes: int,
    config: Dict[str, Any],
) -> tf.keras.Model:
    """Build Variation 2 (Pure CNN): Embedding -> Conv1D -> MaxPool -> Conv1D -> GlobalMaxPool -> Dense -> Dropout -> Output."""
    m_cfg = config["model"]
    max_len = int(config["max_len"])

    inputs = layers.Input(shape=(max_len,), dtype="int32", name="url_char_input")
    x = layers.Embedding(
        input_dim=vocab_size,
        output_dim=int(m_cfg["embedding_dim"]),
        name="char_embedding",
    )(inputs)
    x = layers.Conv1D(
        filters=int(m_cfg["conv_filters"]),
        kernel_size=int(m_cfg["conv_kernel_size"]),
        padding="same",
        activation="relu",
        name="conv1d_block1",
    )(x)
    x = layers.MaxPooling1D(pool_size=2, name="maxpool_1d")(x)
    x = layers.Conv1D(
        filters=int(m_cfg["conv_filters"]),
        kernel_size=int(m_cfg["conv2_kernel_size"]),
        padding="same",
        activation="relu",
        name="conv1d_block2",
    )(x)
    x = layers.GlobalMaxPooling1D(name="global_maxpool_1d")(x)
    x = layers.Dense(
        int(m_cfg["dense_units"]),
        activation="relu",
        name="dense_fusion",
    )(x)
    x = layers.Dropout(float(m_cfg["dropout_rate"]), name="dropout_reg")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="output_softmax")(x)

    return models.Model(inputs=inputs, outputs=outputs, name="variation_2_pure_cnn_2xconv1d")


def compile_model(model: tf.keras.Model, learning_rate: float) -> tf.keras.Model:
    """Compile a Keras classification model with Adam and sparse categorical crossentropy."""
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def _get_layer_output_shape(layer: tf.keras.layers.Layer) -> str:
    """Safely extract output shape across both Keras 2 and Keras 3."""
    output_tensor = getattr(layer, "output", None)
    if output_tensor is not None and hasattr(output_tensor, "shape"):
        return str(tuple(output_tensor.shape))
    output_shape = getattr(layer, "output_shape", None)
    if output_shape is not None:
        return str(output_shape)
    return "N/A"


def _get_layer_activation(layer: tf.keras.layers.Layer) -> str:
    """Safely extract activation function name, including Bidirectional wrappers."""
    if isinstance(layer, layers.Bidirectional):
        fwd = layer.forward_layer
        act = getattr(fwd, "activation", None)
        rec_act = getattr(fwd, "recurrent_activation", None)
        act_name = getattr(act, "__name__", str(act)) if act else "-"
        rec_name = getattr(rec_act, "__name__", str(rec_act)) if rec_act else "-"
        return f"{act_name} (recurrent: {rec_name})"
    act = getattr(layer, "activation", None)
    if act is not None:
        return getattr(act, "__name__", str(act))
    return "-"


def extract_architecture_table(model: tf.keras.Model) -> pd.DataFrame:
    """Extract architecture summary table (Layer Name, Type, Output Shape, Activation, Params)."""
    rows: List[Dict[str, Any]] = []
    for layer in model.layers:
        layer_type = layer.__class__.__name__
        if isinstance(layer, layers.Bidirectional):
            layer_type = f"Bidirectional({layer.forward_layer.__class__.__name__})"
        rows.append(
            {
                "Layer Name": layer.name,
                "Layer Type": layer_type,
                "Output Shape": _get_layer_output_shape(layer),
                "Activation": _get_layer_activation(layer),
                "Parameters": int(layer.count_params()),
            }
        )
    return pd.DataFrame(rows)
