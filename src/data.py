from __future__ import annotations

from pathlib import Path
from tensorflow.keras.preprocessing.image import ImageDataGenerator


def resolve_data_dirs(cfg: dict) -> tuple[Path, Path]:
    data_cfg = cfg["data"]
    root = Path(data_cfg["root"])
    train_dir = root / data_cfg.get("train_dir", "train")
    test_dir = root / data_cfg.get("test_dir", "test")
    if not train_dir.exists():
        raise FileNotFoundError(f"Train directory not found: {train_dir}")
    if not test_dir.exists():
        raise FileNotFoundError(f"Test directory not found: {test_dir}")
    return train_dir, test_dir


def build_train_valid_generators(cfg: dict, model_cfg: dict):
    train_dir, _ = resolve_data_dirs(cfg)
    train_cfg = cfg["training"]
    data_cfg = cfg["data"]

    image_size = tuple(model_cfg["image_size"])
    color_mode = model_cfg["color_mode"]
    batch_size = int(train_cfg["batch_size"])
    seed = int(cfg["project"].get("seed", 42))

    train_gen = ImageDataGenerator(
        rescale=1.0 / 255.0,
        validation_split=float(train_cfg.get("validation_split", 0.2)),
        rotation_range=20,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.1,
        brightness_range=[0.9, 1.0],
        horizontal_flip=True,
        fill_mode="nearest",
    )

    train_set = train_gen.flow_from_directory(
        train_dir,
        target_size=image_size,
        color_mode=color_mode,
        classes=data_cfg["class_map"],
        class_mode="binary",
        batch_size=batch_size,
        subset="training",
        seed=seed,
        shuffle=True,
    )

    valid_set = train_gen.flow_from_directory(
        train_dir,
        target_size=image_size,
        color_mode=color_mode,
        classes=data_cfg["class_map"],
        class_mode="binary",
        batch_size=batch_size,
        subset="validation",
        seed=seed,
        shuffle=False,
    )

    return train_set, valid_set


def build_test_generator(cfg: dict, model_cfg: dict):
    _, test_dir = resolve_data_dirs(cfg)
    train_cfg = cfg["training"]
    data_cfg = cfg["data"]

    test_gen = ImageDataGenerator(rescale=1.0 / 255.0)
    return test_gen.flow_from_directory(
        test_dir,
        target_size=tuple(model_cfg["image_size"]),
        color_mode=model_cfg["color_mode"],
        classes=data_cfg["class_map"],
        class_mode="binary",
        batch_size=int(train_cfg["batch_size"]),
        shuffle=False,
    )
