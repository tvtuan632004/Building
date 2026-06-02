from __future__ import annotations

from tensorflow.keras import Sequential
from tensorflow.keras.applications import DenseNet121
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout


def build_densenet121_g5(input_shape=(160, 160, 3), base_trainable=False):
    base_model = DenseNet121(weights="imagenet", include_top=False, input_shape=input_shape)
    base_model.trainable = bool(base_trainable)

    return Sequential([
        base_model,
        GlobalAveragePooling2D(),
        Dense(64, activation="relu"),
        Dropout(0.3),
        Dense(1, activation="sigmoid", dtype="float32"),
    ], name="DenseNet121_G5")
