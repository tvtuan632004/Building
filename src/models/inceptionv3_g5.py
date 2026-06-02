from __future__ import annotations

from tensorflow.keras import Sequential
from tensorflow.keras.applications import InceptionV3
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout


def build_inceptionv3_g5(input_shape=(128, 128, 3), fine_tune_last_n=30):
    base_model = InceptionV3(weights="imagenet", include_top=False, input_shape=input_shape)
    base_model.trainable = False
    if fine_tune_last_n and fine_tune_last_n > 0:
        for layer in base_model.layers[-int(fine_tune_last_n):]:
            layer.trainable = True

    return Sequential([
        base_model,
        GlobalAveragePooling2D(),
        Dense(256, activation="relu"),
        Dropout(0.3),
        Dense(1, activation="sigmoid", dtype="float32"),
    ], name="InceptionV3_G5")
