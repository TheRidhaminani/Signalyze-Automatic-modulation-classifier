"""
tests/test_loader.py
--------------------
Unit tests for the data loader.
Run with: pytest tests/
"""

import pytest
import numpy as np
import pickle
import os
import tempfile


def _make_fake_dataset(path: str, num_mods=3, num_snr=3, samples_per=10):
    """Create a minimal fake RML-format pickle for testing."""
    mods = ["BPSK", "QPSK", "8PSK"][:num_mods]
    snrs = list(range(-4, -4 + num_snr * 2, 2))
    data = {}
    for mod in mods:
        for snr in snrs:
            data[(mod, snr)] = np.random.randn(samples_per, 2, 128).astype(np.float32)
    with open(path, "wb") as f:
        pickle.dump(data, f)
    return data


def test_load_dataset_basic():
    from src.data.loader import load_dataset
    with tempfile.TemporaryDirectory() as tmp:
        pkl = os.path.join(tmp, "fake.pkl")
        _make_fake_dataset(pkl, num_mods=3, num_snr=3, samples_per=10)
        X, y, snrs = load_dataset(pkl)
        assert X.shape == (90, 2, 128), f"Unexpected shape: {X.shape}"
        assert len(y) == 90
        assert len(snrs) == 90


def test_load_dataset_snr_filter():
    from src.data.loader import load_dataset
    with tempfile.TemporaryDirectory() as tmp:
        pkl = os.path.join(tmp, "fake.pkl")
        _make_fake_dataset(pkl, num_mods=2, num_snr=5, samples_per=10)
        # SNRs will be -4, -2, 0, 2, 4 — filter >= 0 should give 3 SNR levels
        X, y, snrs = load_dataset(pkl, snr_filter=0)
        assert all(s >= 0 for s in snrs)


def test_load_dataset_file_not_found():
    from src.data.loader import load_dataset
    with pytest.raises(FileNotFoundError):
        load_dataset("nonexistent/path.pkl")
