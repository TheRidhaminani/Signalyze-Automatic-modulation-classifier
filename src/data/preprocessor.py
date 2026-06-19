"""
src/data/preprocessor.py
------------------------
Preprocesses raw IQ samples:
  1. Reshapes (N, 2, 128) → (N, 128, 2)  for Conv1D / LSTM
  2. Z-score normalizes each channel
  3. Encodes string labels → integer indices → one-hot vectors
  4. Stratified train / val / test split
  5. Saves processed arrays to disk
"""

import os
import pickle
import logging
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from keras.utils import to_categorical

logger = logging.getLogger("amc.data.preprocessor")


def preprocess(X: np.ndarray, y: list, snrs: list, cfg: dict):
    """
    Full preprocessing pipeline.

    Returns:
        X_train, X_val, X_test  : np.ndarray  (N, 128, 2)
        y_train, y_val, y_test  : np.ndarray  (N, num_classes)  one-hot
        snr_train, snr_val, snr_test : list[int]
        le                      : fitted LabelEncoder
    """
    logger.info("Starting preprocessing ...")

    # ── 1. Reshape: (N, 2, 128) → (N, 128, 2) ───────────────
    X = np.transpose(X, (0, 2, 1))   # now (N, 128, 2)
    logger.info(f"Reshaped X to {X.shape}")

    # ── 2. Z-score normalisation ─────────────────────────────
    if cfg["data"]["normalize"]:
        mean = X.mean(axis=(0, 1), keepdims=True)
        std  = X.std(axis=(0, 1), keepdims=True) + 1e-8
        X = (X - mean) / std
        logger.info("Z-score normalisation applied.")

    # ── 3. Label encoding ────────────────────────────────────
    le = LabelEncoder()
    y_int = le.fit_transform(y)                          # (N,) integers
    y_onehot = to_categorical(y_int, num_classes=len(le.classes_))
    logger.info(f"Classes encoded: {list(le.classes_)}")

    snrs_arr = np.array(snrs)

    # ── 4. Stratified split ──────────────────────────────────
    tr = cfg["data"]["train_ratio"]
    vr = cfg["data"]["val_ratio"]
    te = cfg["data"]["test_ratio"]

    # First split: train vs (val+test)
    X_train, X_tmp, y_train, y_tmp, snr_train, snr_tmp = train_test_split(
        X, y_onehot, snrs_arr,
        test_size=(vr + te),
        random_state=cfg["project"]["seed"],
        stratify=y_int,
    )

    # Second split: val vs test
    val_frac = vr / (vr + te)
    y_tmp_int = np.argmax(y_tmp, axis=1)
    X_val, X_test, y_val, y_test, snr_val, snr_test = train_test_split(
        X_tmp, y_tmp, snr_tmp,
        test_size=(1 - val_frac),
        random_state=cfg["project"]["seed"],
        stratify=y_tmp_int,
    )

    logger.info(
        f"Split sizes — Train: {len(X_train)} | "
        f"Val: {len(X_val)} | Test: {len(X_test)}"
    )

    # ── 5. Save to disk ──────────────────────────────────────
    out_dir = cfg["data"]["processed_dir"]
    os.makedirs(out_dir, exist_ok=True)

    np.save(os.path.join(out_dir, "X_train.npy"), X_train)
    np.save(os.path.join(out_dir, "X_val.npy"),   X_val)
    np.save(os.path.join(out_dir, "X_test.npy"),  X_test)
    np.save(os.path.join(out_dir, "y_train.npy"), y_train)
    np.save(os.path.join(out_dir, "y_val.npy"),   y_val)
    np.save(os.path.join(out_dir, "y_test.npy"),  y_test)
    np.save(os.path.join(out_dir, "snr_train.npy"), snr_train)
    np.save(os.path.join(out_dir, "snr_val.npy"),   snr_val)
    np.save(os.path.join(out_dir, "snr_test.npy"),  snr_test)

    le_path = os.path.join(out_dir, "label_encoder.pkl")
    with open(le_path, "wb") as f:
        pickle.dump(le, f)

    logger.info(f"Processed data saved to '{out_dir}/'")

    return X_train, X_val, X_test, y_train, y_val, y_test, snr_train, snr_val, snr_test, le


def load_processed(cfg: dict):
    """Load already-processed arrays from disk (skip re-processing)."""
    d = cfg["data"]["processed_dir"]
    logger.info(f"Loading processed data from '{d}/' ...")

    X_train = np.load(os.path.join(d, "X_train.npy"))
    X_val   = np.load(os.path.join(d, "X_val.npy"))
    X_test  = np.load(os.path.join(d, "X_test.npy"))
    y_train = np.load(os.path.join(d, "y_train.npy"))
    y_val   = np.load(os.path.join(d, "y_val.npy"))
    y_test  = np.load(os.path.join(d, "y_test.npy"))
    snr_train = np.load(os.path.join(d, "snr_train.npy"))
    snr_val   = np.load(os.path.join(d, "snr_val.npy"))
    snr_test  = np.load(os.path.join(d, "snr_test.npy"))

    with open(os.path.join(d, "label_encoder.pkl"), "rb") as f:
        le = pickle.load(f)

    logger.info("Processed data loaded successfully.")
    return X_train, X_val, X_test, y_train, y_val, y_test, snr_train, snr_val, snr_test, le
