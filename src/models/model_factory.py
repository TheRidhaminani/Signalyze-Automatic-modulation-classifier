"""
src/models/model_factory.py
---------------------------
Selects and returns the correct model based on config["model"]["name"].
"""

import logging
from src.models.cnn_lstm import build_cnn_lstm
from src.models.resnet   import build_resnet

logger = logging.getLogger("amc.models.factory")

MODELS = {
    "cnn_lstm": build_cnn_lstm,
    "resnet":   build_resnet,
}


def get_model(cfg: dict):
    """
    Return a compiled Keras model based on config.

    Args:
        cfg: Full config dict.

    Returns:
        Compiled Keras Model.

    Raises:
        ValueError: If model name is not recognised.
    """
    name = cfg["model"]["name"].lower()
    if name not in MODELS:
        raise ValueError(
            f"Unknown model '{name}'. "
            f"Available options: {list(MODELS.keys())}"
        )
    logger.info(f"Building model: '{name}'")
    return MODELS[name](cfg)
