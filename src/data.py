"""Data loading, deduplication, stratified splitting, and character encoding."""

from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight


def load_and_prepare_data(
    csv_path: str,
    config: Dict[str, Any],
) -> Dict[str, Any]:
    """Load malicious_phish.csv, deduplicate URLs, optionally sample, and split 70/15/15.

    Args:
        csv_path: Path to malicious_phish.csv containing 'url' and 'type' columns.
        config: Experiment configuration dictionary.

    Returns:
        Dictionary containing train/val/test URLs and encoded integer labels,
        label mappings, and dataset statistics (raw, deduplicated, split counts).
    """
    seed = int(config["seed"])
    sample_size = config.get("sample_size")
    splits = config["splits"]

    df_raw = pd.read_csv(csv_path)
    if "url" not in df_raw.columns or "type" not in df_raw.columns:
        raise ValueError(
            f"Expected columns 'url' and 'type' in {csv_path}, found {list(df_raw.columns)}"
        )

    df = df_raw[["url", "type"]].copy()
    df["url"] = df["url"].astype(str).str.strip()
    df["type"] = df["type"].astype(str).str.strip()
    df = df.dropna(subset=["url", "type"])
    df = df[(df["url"] != "") & (df["type"] != "") & (df["url"] != "nan")]

    raw_count = len(df)
    raw_counts = df["type"].value_counts().to_dict()

    df_dedup = df.drop_duplicates(subset=["url"]).reset_index(drop=True)
    dedup_count = len(df_dedup)
    dedup_counts = df_dedup["type"].value_counts().to_dict()

    if sample_size is not None and int(sample_size) < len(df_dedup):
        df_work, _ = train_test_split(
            df_dedup,
            train_size=int(sample_size),
            stratify=df_dedup["type"],
            random_state=seed,
        )
        df_work = df_work.reset_index(drop=True)
    else:
        df_work = df_dedup

    class_names = sorted(df_work["type"].unique().tolist())
    label2idx = {label: idx for idx, label in enumerate(class_names)}
    idx2label = {idx: label for label, idx in label2idx.items()}
    df_work["label"] = df_work["type"].map(label2idx)

    train_ratio = float(splits["train"])
    val_ratio = float(splits["val"])
    test_ratio = float(splits["test"])
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("Train, val, and test split ratios must sum to 1.0")

    df_train, df_temp = train_test_split(
        df_work,
        train_size=train_ratio,
        stratify=df_work["label"],
        random_state=seed,
    )
    relative_test_ratio = test_ratio / (val_ratio + test_ratio)
    df_val, df_test = train_test_split(
        df_temp,
        test_size=relative_test_ratio,
        stratify=df_temp["label"],
        random_state=seed,
    )

    split_counts = {
        "train": df_train["type"].value_counts().to_dict(),
        "val": df_val["type"].value_counts().to_dict(),
        "test": df_test["type"].value_counts().to_dict(),
    }

    return {
        "train_urls": df_train["url"].tolist(),
        "val_urls": df_val["url"].tolist(),
        "test_urls": df_test["url"].tolist(),
        "y_train": df_train["label"].to_numpy(dtype=np.int32),
        "y_val": df_val["label"].to_numpy(dtype=np.int32),
        "y_test": df_test["label"].to_numpy(dtype=np.int32),
        "class_names": class_names,
        "label2idx": label2idx,
        "idx2label": idx2label,
        "stats": {
            "raw_count": raw_count,
            "dedup_count": dedup_count,
            "duplicates_removed": raw_count - dedup_count,
            "working_count": len(df_work),
            "raw_counts": raw_counts,
            "dedup_counts": dedup_counts,
            "split_counts": split_counts,
        },
    }


def build_char_vocab(train_urls: List[str]) -> Dict[str, int]:
    """Build character-to-index mapping strictly from training URLs.

    Index 0 is reserved for <PAD> and index 1 is reserved for <UNK>.
    """
    unique_chars = sorted({ch for url in train_urls for ch in url})
    char2idx: Dict[str, int] = {"<PAD>": 0, "<UNK>": 1}
    for idx, ch in enumerate(unique_chars, start=2):
        char2idx[ch] = idx
    return char2idx


def encode_urls(
    urls: List[str],
    char2idx: Dict[str, int],
    max_len: int = 200,
) -> np.ndarray:
    """Encode a list of URLs into a fixed-length int32 matrix (right-padded/truncated)."""
    unk_idx = char2idx["<UNK>"]
    encoded = np.zeros((len(urls), max_len), dtype=np.int32)
    for row_idx, url in enumerate(urls):
        limit = min(len(url), max_len)
        for col_idx in range(limit):
            encoded[row_idx, col_idx] = char2idx.get(url[col_idx], unk_idx)
    return encoded


def compute_balanced_class_weights(y_train: np.ndarray) -> Dict[int, float]:
    """Compute balanced class weights from training labels."""
    classes = np.unique(y_train)
    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=y_train,
    )
    return {int(cls): float(w) for cls, w in zip(classes, weights)}
