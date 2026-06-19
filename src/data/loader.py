"""
src/data/loader.py
------------------
Loads the RadioML 2016.10a pickle dataset and returns:
  - X  : np.ndarray of shape (N, 2, 128)  — raw I/Q samples
  - y  : list of modulation label strings
  - snr: list of SNR integer values (dB)
"""

import pickle
import os
import logging
import numpy as np

logger = logging.getLogger("amc.data.loader")


def load_dataset(pkl_path: str, snr_filter: int = None):
    """
    Load RML2016.10a pickle file.

    Args:
        pkl_path:   Path to the .pkl dataset file.
        snr_filter: If set (e.g. 0), only return samples with SNR >= snr_filter.

    Returns:
        X   : np.ndarray (N, 2, 128)  — IQ data
        y   : list[str]               — modulation class labels
        snrs: list[int]               — SNR values per sample
    """
    if not os.path.exists(pkl_path):
        raise FileNotFoundError(
            f"\n[ERROR] Dataset not found at: {pkl_path}\n"
            "Please download from:\n"
            "  https://zenodo.org/records/18397070\n"
            "and place the .pkl file at data/raw/RML2016.10a.pkl\n"
        )

    logger.info(f"Loading dataset from {pkl_path} ...")

    # The file may be pickled with protocol 0 (ASCII) — handle both py2/py3
    try:
        with open(pkl_path, "rb") as f:
            data = pickle.load(f, encoding="latin1")
    except Exception as e:
        raise RuntimeError(f"Failed to load dataset: {e}")

    X_list, y_list, snr_list = [], [], []

    for (mod, snr), samples in data.items():
        # samples shape: (1000, 2, 128)
        if snr_filter is not None and snr < snr_filter:
            continue
        for sample in samples:
            X_list.append(sample)
            y_list.append(mod)
            snr_list.append(snr)

    X = np.array(X_list, dtype=np.float32)   # (N, 2, 128)
    logger.info(
        f"Dataset loaded: {X.shape[0]} samples | "
        f"Classes: {sorted(set(y_list))} | "
        f"SNR range: [{min(snr_list)}, {max(snr_list)}] dB"
    )

    return X, y_list, snr_list
