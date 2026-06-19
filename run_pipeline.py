"""
run_pipeline.py
---------------
Master script — runs the complete AMC pipeline end-to-end:

  1. Load config & setup
  2. Load dataset
  3. Preprocess & split
  4. Build model
  5. Train
  6. Evaluate
  7. Generate plots & reports

Usage:
    python run_pipeline.py
    python run_pipeline.py --config configs/config.yaml
    python run_pipeline.py --skip-preprocess   (if data/processed/ already exists)
"""

import argparse
import os
import sys
import time

# ── Make src importable ───────────────────────────────────────
sys.path.insert(0, os.path.dirname(__file__))

from src.utils.logger      import get_pipeline_logger, get_training_logger
from src.utils.helpers     import load_config, set_global_seed, check_gpu, ensure_dirs
from src.data.loader       import load_dataset
from src.data.preprocessor import preprocess, load_processed
from src.models.model_factory import get_model
from src.training.trainer  import train
from src.evaluation.evaluator import (
    evaluate,
    plot_confusion_matrix,
    plot_accuracy_vs_snr,
    plot_training_curves,
)


def parse_args():
    parser = argparse.ArgumentParser(description="AMC Pipeline Runner")
    parser.add_argument(
        "--config", default="configs/config.yaml",
        help="Path to YAML config file",
    )
    parser.add_argument(
        "--skip-preprocess", action="store_true",
        help="Skip loading/preprocessing if processed data already exists",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # ── 0. Config ─────────────────────────────────────────────
    cfg = load_config(args.config)
    ensure_dirs(cfg)

    log = get_pipeline_logger(cfg)
    get_training_logger(cfg)   # initialise training logger (file handler attached)

    log.info("=" * 70)
    log.info(f"  Automatic Modulation Classifier — {cfg['project']['name']} v{cfg['project']['version']}")
    log.info("=" * 70)

    # ── 1. Reproducibility & GPU ──────────────────────────────
    set_global_seed(cfg["project"]["seed"])
    check_gpu()

    start_time = time.time()

    # ── 2. Data ───────────────────────────────────────────────
    processed_dir = cfg["data"]["processed_dir"]
    processed_exists = os.path.exists(os.path.join(processed_dir, "X_train.npy"))

    if args.skip_preprocess and processed_exists:
        log.info("--skip-preprocess flag set; loading processed data from disk.")
        (X_train, X_val, X_test,
         y_train, y_val, y_test,
         snr_train, snr_val, snr_test, le) = load_processed(cfg)
    else:
        log.info("Step 1/5 — Loading raw dataset ...")
        X, y, snrs = load_dataset(
            cfg["data"]["raw_path"],
            snr_filter=cfg["data"]["snr_filter"],
        )

        log.info("Step 2/5 — Preprocessing & splitting ...")
        (X_train, X_val, X_test,
         y_train, y_val, y_test,
         snr_train, snr_val, snr_test, le) = preprocess(X, y, snrs, cfg)

    # ── 3. Model ──────────────────────────────────────────────
    log.info("Step 3/5 — Building model ...")
    model = get_model(cfg)
    model.summary()

    # ── 4. Train ──────────────────────────────────────────────
    log.info("Step 4/5 — Training ...")
    history = train(model, X_train, y_train, X_val, y_val, cfg)

    # ── 5. Evaluate ───────────────────────────────────────────
    log.info("Step 5/5 — Evaluating ...")

    # Load best checkpoint weights
    ckpt = cfg["training"]["checkpoint"]["filepath"]
    if os.path.exists(ckpt):
        model.load_weights(ckpt)
        log.info(f"Loaded best weights from {ckpt}")

    y_pred_int, y_true_int, test_acc = evaluate(model, X_test, y_test, le, cfg)

    if cfg["results"]["save_confusion_matrix"]:
        plot_confusion_matrix(y_true_int, y_pred_int, le, cfg)

    if cfg["results"]["save_snr_curve"]:
        import numpy as np
        snr_test_arr = snr_test if hasattr(snr_test, "__len__") else list(snr_test)
        import numpy as _np
        snr_test_np = _np.array(snr_test_arr)
        plot_accuracy_vs_snr(model, X_test, y_test, snr_test_np, le, cfg)

    if cfg["results"]["save_training_curves"]:
        plot_training_curves(history, cfg)

    elapsed = time.time() - start_time
    log.info("=" * 70)
    log.info(f"  Pipeline complete in {elapsed/60:.1f} minutes")
    log.info(f"  Final Test Accuracy: {test_acc*100:.2f}%")
    log.info(f"  Model saved to:      {ckpt}")
    log.info(f"  Plots saved to:      {cfg['results']['plots_dir']}/")
    log.info(f"  Report saved to:     {cfg['results']['reports_dir']}/")
    log.info("=" * 70)


if __name__ == "__main__":
    main()
