"""
tests/test_preprocessor.py
--------------------------
Unit tests for data preprocessing.
"""

import numpy as np
import tempfile
import os


def _base_cfg(tmp_dir):
    return {
        "project": {"seed": 42},
        "data": {
            "processed_dir": tmp_dir,
            "train_ratio": 0.70,
            "val_ratio": 0.15,
            "test_ratio": 0.15,
            "normalize": True,
        },
    }


def test_preprocess_shapes():
    from src.data.preprocessor import preprocess
    with tempfile.TemporaryDirectory() as tmp:
        cfg = _base_cfg(tmp)
        N = 220
        X = np.random.randn(N, 2, 128).astype(np.float32)
        y = (["BPSK"] * 20 + ["QPSK"] * 20 + ["8PSK"] * 20 +
             ["QAM16"] * 20 + ["QAM64"] * 20 + ["CPFSK"] * 20 +
             ["GFSK"] * 20 + ["PAM4"] * 20 + ["AM-DSB"] * 20 +
             ["AM-SSB"] * 20 + ["WBFM"] * 20)
        snrs = [0] * N

        res = preprocess(X, y, snrs, cfg)
        X_train, X_val, X_test = res[0], res[1], res[2]

        # Check shape transposed correctly: (N, 128, 2)
        assert X_train.shape[1:] == (128, 2)
        assert X_val.shape[1:]   == (128, 2)
        assert X_test.shape[1:]  == (128, 2)

        # Check total counts
        total = len(X_train) + len(X_val) + len(X_test)
        assert total == N


def test_preprocess_saves_files():
    from src.data.preprocessor import preprocess
    with tempfile.TemporaryDirectory() as tmp:
        cfg = _base_cfg(tmp)
        N = 110
        X = np.random.randn(N, 2, 128).astype(np.float32)
        y = (["BPSK"] * 10 + ["QPSK"] * 10 + ["8PSK"] * 10 +
             ["QAM16"] * 10 + ["QAM64"] * 10 + ["CPFSK"] * 10 +
             ["GFSK"] * 10 + ["PAM4"] * 10 + ["AM-DSB"] * 10 +
             ["AM-SSB"] * 10 + ["WBFM"] * 10)
        snrs = [2] * N

        preprocess(X, y, snrs, cfg)

        for fname in ["X_train.npy", "X_val.npy", "X_test.npy",
                      "y_train.npy", "y_val.npy", "y_test.npy",
                      "label_encoder.pkl"]:
            assert os.path.exists(os.path.join(tmp, fname)), f"Missing: {fname}"
