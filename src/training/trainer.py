"""
src/training/trainer.py
-----------------------
Training loop with:
  - ModelCheckpoint (saves best model)
  - EarlyStopping
  - ReduceLROnPlateau
  - Custom per-epoch logging callback
"""

import os
import logging
import numpy as np
import tensorflow as tf
from tensorflow.keras import callbacks as keras_callbacks

logger = logging.getLogger("amc.training")


# ─────────────────────────────────────────────────────────────
# Custom Keras callback: writes per-epoch metrics to logger
# ─────────────────────────────────────────────────────────────
class LoggingCallback(keras_callbacks.Callback):
    def __init__(self, log: logging.Logger):
        super().__init__()
        self.log = log

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        self.log.info(
            f"Epoch {epoch+1:>4} | "
            f"loss: {logs.get('loss', 0):.4f} | "
            f"acc: {logs.get('accuracy', 0):.4f} | "
            f"val_loss: {logs.get('val_loss', 0):.4f} | "
            f"val_acc: {logs.get('val_accuracy', 0):.4f} | "
            f"lr: {float(tf.keras.backend.get_value(self.model.optimizer.learning_rate)):.6f}"
        )


def build_callbacks(cfg: dict) -> list:
    """Build and return all Keras training callbacks."""
    cbs = []

    # ── ModelCheckpoint ───────────────────────────────────────
    ckpt_cfg = cfg["training"]["checkpoint"]
    os.makedirs(os.path.dirname(ckpt_cfg["filepath"]), exist_ok=True)
    cbs.append(
        keras_callbacks.ModelCheckpoint(
            filepath=ckpt_cfg["filepath"],
            monitor=ckpt_cfg["monitor"],
            save_best_only=ckpt_cfg["save_best_only"],
            verbose=0,
        )
    )
    logger.info(f"ModelCheckpoint → {ckpt_cfg['filepath']}")

    # ── EarlyStopping ─────────────────────────────────────────
    es_cfg = cfg["training"]["early_stopping"]
    cbs.append(
        keras_callbacks.EarlyStopping(
            monitor=es_cfg["monitor"],
            patience=es_cfg["patience"],
            restore_best_weights=es_cfg["restore_best_weights"],
            verbose=1,
        )
    )
    logger.info(f"EarlyStopping: patience={es_cfg['patience']}")

    # ── ReduceLROnPlateau ─────────────────────────────────────
    lr_cfg = cfg["training"]["lr_scheduler"]
    cbs.append(
        keras_callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=lr_cfg["factor"],
            patience=lr_cfg["patience"],
            min_lr=lr_cfg["min_lr"],
            verbose=1,
        )
    )
    logger.info(f"ReduceLROnPlateau: factor={lr_cfg['factor']}, patience={lr_cfg['patience']}")

    # ── Logging callback ──────────────────────────────────────
    cbs.append(LoggingCallback(logger))

    return cbs


def train(model, X_train, y_train, X_val, y_val, cfg: dict):
    """
    Run training loop.

    Args:
        model:   Compiled Keras model.
        X_train, y_train: Training data.
        X_val, y_val:     Validation data.
        cfg:     Full config dict.

    Returns:
        history: Keras History object.
    """
    t_cfg = cfg["training"]

    logger.info("=" * 60)
    logger.info("Starting training ...")
    logger.info(f"  Epochs:      {t_cfg['epochs']}")
    logger.info(f"  Batch size:  {t_cfg['batch_size']}")
    logger.info(f"  LR:          {t_cfg['learning_rate']}")
    logger.info(f"  Train size:  {len(X_train)}")
    logger.info(f"  Val size:    {len(X_val)}")
    logger.info("=" * 60)

    cbs = build_callbacks(cfg)

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=t_cfg["epochs"],
        batch_size=t_cfg["batch_size"],
        callbacks=cbs,
        verbose=0,          # suppress Keras default output; use our callback
        shuffle=True,
    )

    best_val_acc = max(history.history.get("val_accuracy", [0]))
    logger.info(f"Training complete. Best val_accuracy: {best_val_acc:.4f}")

    return history
