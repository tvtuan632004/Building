from __future__ import annotations

from tensorflow.keras.optimizers import Adam
from .cnn_g5 import build_cnn_g5
from .densenet121_g5 import build_densenet121_g5
from .inceptionv3_g5 import build_inceptionv3_g5


def build_model(model_name: str, model_cfg: dict, learning_rate: float = 1e-4):
    h, w = model_cfg["image_size"]
    c = int(model_cfg["channels"])
    input_shape = (h, w, c)

    if model_name == "cnn_g5":
        model = build_cnn_g5(input_shape)
    elif model_name == "densenet121_g5":
        model = build_densenet121_g5(input_shape, model_cfg.get("base_trainable", False))
    elif model_name == "inceptionv3_g5":
        model = build_inceptionv3_g5(input_shape, model_cfg.get("fine_tune_last_n", 30))
    else:
        raise ValueError(f"Unknown model: {model_name}")

    model.compile(
        optimizer=Adam(learning_rate=float(learning_rate)),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model
