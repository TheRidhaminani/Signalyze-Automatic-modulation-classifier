"""
src/utils/logger.py
-------------------
Centralized logging setup for the AMC pipeline.
Creates both a console handler and a rotating file handler.
"""

import logging
import os
from logging.handlers import RotatingFileHandler
from datetime import datetime


def get_logger(name: str, log_file: str = None, level: str = "INFO") -> logging.Logger:
    """
    Build and return a logger with console + optional file output.

    Args:
        name:     Logger name (usually __name__ of the calling module).
        log_file: Path to the log file. If None, logs to console only.
        level:    Logging level string ('DEBUG', 'INFO', 'WARNING', 'ERROR').

    Returns:
        Configured Logger instance.
    """
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logger = logging.getLogger(name)

    # Avoid adding duplicate handlers on repeated calls
    if logger.handlers:
        return logger

    logger.setLevel(numeric_level)

    fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # ── Console handler ──────────────────────────────────────
    ch = logging.StreamHandler()
    ch.setLevel(numeric_level)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    # ── File handler (rotating, max 5 MB × 3 backups) ────────
    if log_file:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        fh = RotatingFileHandler(
            log_file, maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8"
        )
        fh.setLevel(numeric_level)
        fh.setFormatter(fmt)
        logger.addHandler(fh)

    return logger


def get_pipeline_logger(cfg: dict) -> logging.Logger:
    """Convenience wrapper: returns the root pipeline logger."""
    return get_logger(
        name="amc.pipeline",
        log_file=cfg["logging"]["pipeline_log"],
        level=cfg["logging"]["level"],
    )


def get_training_logger(cfg: dict) -> logging.Logger:
    """Convenience wrapper: returns the training-specific logger."""
    return get_logger(
        name="amc.training",
        log_file=cfg["logging"]["training_log"],
        level=cfg["logging"]["level"],
    )
