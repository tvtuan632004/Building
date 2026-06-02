from __future__ import annotations

import argparse
import json
from pathlib import Path
import pandas as pd
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, CSVLogger, ReduceLROnPlateau

from .config import load_config, get_model_cfg
from .seed import set_seed
from .data import build_train_valid_generators
from .models import build_model


def parse_args():
    p = argparse.ArgumentParser(description="Train casting defect model")
    p.add_argument("--model", required=True, choices=["cnn_g5", "densenet121_g5", "inceptionv3_g5"])
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    return p.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    set_seed(int(cfg["project"].get("seed", 42)))

    if args.epochs is not None:
        cfg["training"]["epochs"] = args.epochs
    if args.batch_size is not None:
        cfg["training"]["batch_size"] = args.batch_size

    model_cfg = get_model_cfg(cfg, args.model)
    artifact_dir = Path(model_cfg["artifact_dir"])
    artifact_dir.mkdir(parents=True, exist_ok=True)

    train_set, valid_set = build_train_valid_generators(cfg, model_cfg)
    model = build_model(args.model, model_cfg, cfg["training"]["learning_rate"])
    model.summary()

    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=int(cfg["training"].get("early_stopping_patience", 2)),
            restore_best_weights=True,
        ),
        ModelCheckpoint(
            filepath=str(artifact_dir / "best.keras"),
            monitor="val_loss",
            save_best_only=True,
            mode="min",
            verbose=1,
        ),
        CSVLogger(str(artifact_dir / "history.csv")),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-7),
    ]

    history = model.fit(
        train_set,
        validation_data=valid_set,
        epochs=int(cfg["training"]["epochs"]),
        callbacks=callbacks,
        verbose=1,
    )

    model.save(artifact_dir / "last.keras")
    with (artifact_dir / "history.json").open("w", encoding="utf-8") as f:
        json.dump({k: [float(x) for x in v] for k, v in history.history.items()}, f, indent=2)

    pd.DataFrame(history.history).to_csv(artifact_dir / "history_final.csv", index=False)
    print(f"\nDone. Artifacts saved to: {artifact_dir}")


if __name__ == "__main__":
    main()
