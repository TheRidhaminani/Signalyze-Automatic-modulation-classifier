"""
src/utils/helpers.py
--------------------
Miscellaneous utility functions: seeding, GPU check, config loading.
"""

import os
import random
import numpy as np
import yaml
import logging

logger = logging.getLogger("amc.helpers")


def set_global_seed(seed: int = 42) -> None:
    """Seed Python, NumPy, and TensorFlow for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
        logger.info(f"Global seed set to {seed}")
    except ImportError:
        logger.warning("TensorFlow not found; only Python/NumPy seeded.")


def load_config(config_path: str = "configs/config.yaml") -> dict:
    """Load YAML configuration file and return as dict."""
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)
    logger.info(f"Config loaded from {config_path}")
    return cfg


def check_gpu() -> None:
    """Log available GPU information."""
    try:
        import tensorflow as tf
        gpus = tf.config.list_physical_devices("GPU")
        if gpus:
            for gpu in gpus:
                logger.info(f"GPU detected: {gpu.name}")
            # Allow memory growth to avoid OOM
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
        else:
            logger.warning("No GPU detected — training on CPU (slower).")
    except ImportError:
        logger.warning("TensorFlow not installed; cannot check GPU.")


def ensure_dirs(cfg: dict) -> None:
    """Create all required output directories if they don't exist."""
    dirs = [
        cfg["data"]["processed_dir"],
        os.path.dirname(cfg["training"]["checkpoint"]["filepath"]),
        cfg["logging"]["log_dir"],
        cfg["results"]["plots_dir"],
        cfg["results"]["reports_dir"],
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)
    logger.info("All output directories verified/created.")
