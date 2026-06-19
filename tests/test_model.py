"""
tests/test_model.py
-------------------
Unit tests for model building.
"""

import numpy as np


def _base_cfg():
    return {
        "model": {
            "name": "cnn_lstm",
            "input_shape": [128, 2],
            "num_classes": 11,
            "dropout_rate": 0.5,
            "cnn_lstm": {
                "conv_filters": [32, 64],
                "kernel_size": 3,
                "lstm_units": [64, 32],
                "dense_units": [128],
            },
            "resnet": {
                "num_blocks": 2,
                "base_filters": 32,
                "dense_units": [128],
            },
        },
        "training": {"learning_rate": 0.001},
    }


def test_cnn_lstm_output_shape():
    from src.models.cnn_lstm import build_cnn_lstm
    cfg = _base_cfg()
    model = build_cnn_lstm(cfg)
    dummy = np.random.randn(4, 128, 2).astype(np.float32)
    out = model.predict(dummy, verbose=0)
    assert out.shape == (4, 11), f"Bad output shape: {out.shape}"
    assert np.allclose(out.sum(axis=1), 1.0, atol=1e-5), "Outputs don't sum to 1"


def test_resnet_output_shape():
    from src.models.resnet import build_resnet
    cfg = _base_cfg()
    model = build_resnet(cfg)
    dummy = np.random.randn(4, 128, 2).astype(np.float32)
    out = model.predict(dummy, verbose=0)
    assert out.shape == (4, 11)


def test_model_factory_unknown():
    from src.models.model_factory import get_model
    import pytest
    cfg = _base_cfg()
    cfg["model"]["name"] = "unknown_model"
    with pytest.raises(ValueError):
        get_model(cfg)
