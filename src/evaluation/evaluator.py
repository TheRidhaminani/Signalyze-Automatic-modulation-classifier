"""
src/evaluation/evaluator.py
---------------------------
Evaluation utilities:
  - Overall accuracy
  - Per-class classification report
  - Confusion matrix plot
  - Accuracy vs SNR plot
  - Training curves plot
"""

import os
import logging
import numpy as np
import matplotlib
matplotlib.use("Agg")   # headless / no display required
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

logger = logging.getLogger("amc.evaluation")


# ─────────────────────────────────────────────────────────────
# 1. Overall evaluation
# ─────────────────────────────────────────────────────────────
def evaluate(model, X_test, y_test, le, cfg: dict):
    """
    Compute and log overall test accuracy and per-class report.

    Returns:
        y_pred_int: np.ndarray of predicted class indices
        y_true_int: np.ndarray of true class indices
    """
    logger.info("Evaluating on test set ...")
    loss, acc = model.evaluate(X_test, y_test, batch_size=512, verbose=0)
    logger.info(f"Test Loss:     {loss:.4f}")
    logger.info(f"Test Accuracy: {acc:.4f}  ({acc*100:.2f}%)")

    y_pred_prob = model.predict(X_test, batch_size=512, verbose=0)
    y_pred_int  = np.argmax(y_pred_prob, axis=1)
    y_true_int  = np.argmax(y_test, axis=1)

    report = classification_report(
        y_true_int, y_pred_int,
        target_names=le.classes_,
        digits=4,
    )
    logger.info("\n" + report)

    # Save report
    rpt_path = os.path.join(cfg["results"]["reports_dir"], "classification_report.txt")
    os.makedirs(cfg["results"]["reports_dir"], exist_ok=True)
    with open(rpt_path, "w") as f:
        f.write(f"Test Loss:     {loss:.4f}\n")
        f.write(f"Test Accuracy: {acc:.4f}\n\n")
        f.write(report)
    logger.info(f"Classification report saved to {rpt_path}")

    return y_pred_int, y_true_int, acc


# ─────────────────────────────────────────────────────────────
# 2. Confusion matrix
# ─────────────────────────────────────────────────────────────
def plot_confusion_matrix(y_true_int, y_pred_int, le, cfg: dict):
    """Save a normalised confusion matrix as PNG."""
    cm = confusion_matrix(y_true_int, y_pred_int, normalize="true")

    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(
        cm, annot=True, fmt=".2f",
        xticklabels=le.classes_,
        yticklabels=le.classes_,
        cmap="Blues", ax=ax,
        linewidths=0.4,
    )
    ax.set_xlabel("Predicted", fontsize=13)
    ax.set_ylabel("True",      fontsize=13)
    ax.set_title("Confusion Matrix (Normalised)", fontsize=15)
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()

    path = os.path.join(cfg["results"]["plots_dir"], "confusion_matrix.png")
    os.makedirs(cfg["results"]["plots_dir"], exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    logger.info(f"Confusion matrix saved to {path}")


# ─────────────────────────────────────────────────────────────
# 3. Accuracy vs SNR
# ─────────────────────────────────────────────────────────────
def plot_accuracy_vs_snr(model, X_test, y_test, snr_test, le, cfg: dict):
    """
    Compute and plot accuracy per SNR level.
    This is the key result for AMC papers — shows where the model works.
    """
    snr_levels = sorted(set(snr_test.tolist()))
    snr_acc    = []

    for snr in snr_levels:
        mask = snr_test == snr
        if mask.sum() == 0:
            continue
        X_snr = X_test[mask]
        y_snr = y_test[mask]

        preds = model.predict(X_snr, batch_size=512, verbose=0)
        acc = np.mean(np.argmax(preds, axis=1) == np.argmax(y_snr, axis=1))
        snr_acc.append(acc)
        logger.info(f"  SNR {snr:+4d} dB → Accuracy: {acc:.4f}")

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(snr_levels, snr_acc, "o-", color="#2563eb", linewidth=2, markersize=6)
    ax.axhline(0.9, color="red", linestyle="--", linewidth=1.5, label="90% target")
    ax.set_xlabel("SNR (dB)", fontsize=13)
    ax.set_ylabel("Classification Accuracy", fontsize=13)
    ax.set_title("Accuracy vs SNR — RML2016.10a", fontsize=15)
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()

    path = os.path.join(cfg["results"]["plots_dir"], "accuracy_vs_snr.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    logger.info(f"Accuracy vs SNR plot saved to {path}")

    return snr_levels, snr_acc


# ─────────────────────────────────────────────────────────────
# 4. Training curves
# ─────────────────────────────────────────────────────────────
def plot_training_curves(history, cfg: dict):
    """Plot and save training & validation loss/accuracy curves."""
    hist = history.history
    epochs = range(1, len(hist["loss"]) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Loss
    ax1.plot(epochs, hist["loss"],     label="Train Loss",  color="#ef4444")
    ax1.plot(epochs, hist["val_loss"], label="Val Loss",    color="#f97316", linestyle="--")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss")
    ax1.set_title("Loss Curves"); ax1.legend(); ax1.grid(alpha=0.3)

    # Accuracy
    ax2.plot(epochs, hist["accuracy"],     label="Train Acc", color="#3b82f6")
    ax2.plot(epochs, hist["val_accuracy"], label="Val Acc",   color="#8b5cf6", linestyle="--")
    ax2.axhline(0.9, color="red", linestyle=":", linewidth=1.5, label="90% target")
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Accuracy")
    ax2.set_title("Accuracy Curves"); ax2.legend(); ax2.grid(alpha=0.3)

    plt.suptitle("Training History", fontsize=15, fontweight="bold")
    plt.tight_layout()

    path = os.path.join(cfg["results"]["plots_dir"], "training_curves.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    logger.info(f"Training curves saved to {path}")
