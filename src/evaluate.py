from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix
import tensorflow as tf

from .config import load_config, get_model_cfg
from .data import build_test_generator


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate trained Keras model")
    p.add_argument("--model", required=True, choices=["cnn_g5", "densenet121_g5", "inceptionv3_g5"])
    p.add_argument("--model-path", required=True)
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--threshold", type=float, default=None)
    p.add_argument("--out-dir", default=None)
    return p.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    model_cfg = get_model_cfg(cfg, args.model)
    threshold = float(args.threshold if args.threshold is not None else cfg["training"].get("threshold", 0.5))
    out_dir = Path(args.out_dir or model_cfg["artifact_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    test_set = build_test_generator(cfg, model_cfg)
    model = tf.keras.models.load_model(args.model_path, compile=False)
    y_prob = model.predict(test_set, verbose=1).reshape(-1)
    y_pred = (y_prob >= threshold).astype(int)
    y_true = test_set.classes.astype(int)

    names = ["Defect", "OK"]
    report = classification_report(y_true, y_pred, target_names=names, digits=4)
    print(report)

    metrics = {
        "threshold": threshold,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "class_indices": test_set.class_indices,
    }
    with (out_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    (out_dir / "classification_report.txt").write_text(report, encoding="utf-8")

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", xticklabels=names, yticklabels=names)
    plt.title(f"Confusion Matrix - {args.model}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(out_dir / "confusion_matrix.png", dpi=160)
    plt.close()

    np.save(out_dir / "y_true.npy", y_true)
    np.save(out_dir / "y_prob.npy", y_prob)
    np.save(out_dir / "y_pred.npy", y_pred)
    print(f"Saved evaluation to: {out_dir}")


if __name__ == "__main__":
    main()
