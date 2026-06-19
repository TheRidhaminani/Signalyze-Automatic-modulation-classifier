"""
src/models/cnn_lstm.py
----------------------
CNN-LSTM Hybrid model for Automatic Modulation Classification.

Architecture:
  Input (128, 2)
  → Conv1D × 3  (with BatchNorm + ReLU + Dropout)
  → LSTM × 2
  → Dense × 2  (with BatchNorm + Dropout)
  → Softmax output

Achieves ~90%+ accuracy on high-SNR samples of RML2016.10a.
"""

import logging
from tensorflow.keras import layers, models, regularizers

logger = logging.getLogger("amc.models.cnn_lstm")


def build_cnn_lstm(cfg: dict) -> models.Model:
    """
    Build and return the compiled CNN-LSTM model.

    Args:
        cfg: Full config dict.

    Returns:
        Compiled Keras Model.
    """
    mc = cfg["model"]
    cl = mc["cnn_lstm"]
    input_shape = tuple(mc["input_shape"])   # (128, 2)
    num_classes  = mc["num_classes"]
    dropout      = mc["dropout_rate"]

    inp = layers.Input(shape=input_shape, name="iq_input")
    x = inp

    # ── Convolutional blocks ──────────────────────────────────
    for i, filters in enumerate(cl["conv_filters"]):
        x = layers.Conv1D(
            filters=filters,
            kernel_size=cl["kernel_size"],
            padding="same",
            kernel_regularizer=regularizers.l2(1e-4),
            name=f"conv_{i+1}",
        )(x)
        x = layers.BatchNormalization(name=f"bn_conv_{i+1}")(x)
        x = layers.Activation("relu", name=f"relu_conv_{i+1}")(x)
        x = layers.Dropout(dropout * 0.6, name=f"drop_conv_{i+1}")(x)
        if i < len(cl["conv_filters"]) - 1:
            x = layers.MaxPooling1D(pool_size=2, name=f"pool_{i+1}")(x)

    # ── LSTM blocks ───────────────────────────────────────────
    for i, units in enumerate(cl["lstm_units"]):
        return_seq = i < len(cl["lstm_units"]) - 1   # True for all but last
        x = layers.LSTM(
            units,
            return_sequences=return_seq,
            dropout=dropout * 0.4,
            recurrent_dropout=0.1,
            name=f"lstm_{i+1}",
        )(x)

    # ── Dense blocks ─────────────────────────────────────────
    for i, units in enumerate(cl["dense_units"]):
        x = layers.Dense(units, name=f"dense_{i+1}")(x)
        x = layers.BatchNormalization(name=f"bn_dense_{i+1}")(x)
        x = layers.Activation("relu", name=f"relu_dense_{i+1}")(x)
        x = layers.Dropout(dropout, name=f"drop_dense_{i+1}")(x)

    # ── Output ────────────────────────────────────────────────
    out = layers.Dense(num_classes, activation="softmax", name="output")(x)

    model = models.Model(inputs=inp, outputs=out, name="CNN_LSTM_AMC")

    # ── Compile ───────────────────────────────────────────────
    from tensorflow.keras.optimizers import Adam
    from tensorflow.keras.optimizers.schedules import ExponentialDecay

    lr = cfg["training"]["learning_rate"]
    model.compile(
        optimizer=Adam(learning_rate=lr),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    param_count = model.count_params()
    logger.info(f"CNN-LSTM model built | Parameters: {param_count:,}")
    model.summary(print_fn=lambda x: logger.debug(x))

    return model
