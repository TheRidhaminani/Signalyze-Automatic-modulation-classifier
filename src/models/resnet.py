"""
src/models/resnet.py
--------------------
1-D Residual Network (ResNet) for Automatic Modulation Classification.
Based on the architecture by O'Shea et al. adapted for RML2016.10a.
"""

import logging
from keras import layers, models, regularizers

logger = logging.getLogger("amc.models.resnet")


def _residual_block(x, filters: int, kernel_size: int = 3, name_prefix: str = "res"):
    """One residual block with skip connection."""
    shortcut = x

    x = layers.Conv1D(filters, kernel_size, padding="same",
                      kernel_regularizer=regularizers.l2(1e-4),
                      name=f"{name_prefix}_conv1")(x)
    x = layers.BatchNormalization(name=f"{name_prefix}_bn1")(x)
    x = layers.Activation("relu", name=f"{name_prefix}_relu1")(x)

    x = layers.Conv1D(filters, kernel_size, padding="same",
                      kernel_regularizer=regularizers.l2(1e-4),
                      name=f"{name_prefix}_conv2")(x)
    x = layers.BatchNormalization(name=f"{name_prefix}_bn2")(x)

    # Adjust shortcut channels if needed
    if shortcut.shape[-1] != filters:
        shortcut = layers.Conv1D(filters, 1, padding="same",
                                 name=f"{name_prefix}_skip")(shortcut)
        shortcut = layers.BatchNormalization(name=f"{name_prefix}_skip_bn")(shortcut)

    x = layers.Add(name=f"{name_prefix}_add")([x, shortcut])
    x = layers.Activation("relu", name=f"{name_prefix}_relu2")(x)
    return x


def build_resnet(cfg: dict) -> models.Model:
    """
    Build and return the compiled ResNet model.

    Args:
        cfg: Full config dict.

    Returns:
        Compiled Keras Model.
    """
    mc = cfg["model"]
    rc = mc["resnet"]
    input_shape = tuple(mc["input_shape"])
    num_classes  = mc["num_classes"]
    dropout      = mc["dropout_rate"]

    inp = layers.Input(shape=input_shape, name="iq_input")

    # ── Stem ─────────────────────────────────────────────────
    x = layers.Conv1D(rc["base_filters"], 7, padding="same",
                      name="stem_conv")(inp)
    x = layers.BatchNormalization(name="stem_bn")(x)
    x = layers.Activation("relu", name="stem_relu")(x)

    # ── Residual blocks ───────────────────────────────────────
    filters = rc["base_filters"]
    for i in range(rc["num_blocks"]):
        x = _residual_block(x, filters, name_prefix=f"res_block{i+1}")
        x = layers.MaxPooling1D(2, name=f"pool_{i+1}")(x)
        x = layers.Dropout(dropout * 0.5, name=f"drop_{i+1}")(x)
        filters = min(filters * 2, 256)

    # ── Global pooling + head ─────────────────────────────────
    x = layers.GlobalAveragePooling1D(name="gap")(x)

    for i, units in enumerate(rc["dense_units"]):
        x = layers.Dense(units, name=f"dense_{i+1}")(x)
        x = layers.BatchNormalization(name=f"bn_dense_{i+1}")(x)
        x = layers.Activation("relu", name=f"relu_dense_{i+1}")(x)
        x = layers.Dropout(dropout, name=f"drop_dense_{i+1}")(x)

    out = layers.Dense(num_classes, activation="softmax", name="output")(x)

    model = models.Model(inputs=inp, outputs=out, name="ResNet_AMC")

    from keras.optimizers import Adam
    lr = cfg["training"]["learning_rate"]
    model.compile(
        optimizer=Adam(learning_rate=lr),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    logger.info(f"ResNet model built | Parameters: {model.count_params():,}")
    return model
