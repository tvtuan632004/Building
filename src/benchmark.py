from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path
import numpy as np
import tensorflow as tf
from PIL import Image

from .preprocess import preprocess_image
from .tflite_utils import TFLiteBinaryClassifier

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def collect_images(folder: str, max_images: int) -> list[Path]:
    root = Path(folder)
    if not root.exists():
        raise FileNotFoundError(root)
    paths = [p for p in root.rglob("*") if p.suffix.lower() in IMG_EXTS]
    paths.sort()
    return paths[:max_images]


def bench_tflite(model_path: str, image_paths: list[Path]) -> dict:
    clf = TFLiteBinaryClassifier(model_path)
    tensors = [preprocess_image(str(p), clf.width, clf.height, clf.channels) for p in image_paths]
    if tensors:
        clf.predict_prob_ok(tensors[0])
    t0 = time.perf_counter()
    for x in tensors:
        clf.predict_prob_ok(x)
    elapsed = time.perf_counter() - t0
    n = len(tensors)
    return {
        "backend": "tflite",
        "images": n,
        "total_seconds": elapsed,
        "fps": n / elapsed if elapsed > 0 else 0,
        "ms_per_image": elapsed * 1000 / n if n else 0,
    }


def bench_keras(model_path: str, image_paths: list[Path], batch_size: int) -> dict:
    model = tf.keras.models.load_model(model_path, compile=False)
    _, h, w, c = model.input_shape
    tensors = [preprocess_image(str(p), int(w), int(h), int(c))[0] for p in image_paths]
    x = np.asarray(tensors, dtype=np.float32)
    if len(x):
        model.predict(x[:1], verbose=0)
    t0 = time.perf_counter()
    model.predict(x, batch_size=batch_size, verbose=0)
    elapsed = time.perf_counter() - t0
    n = len(x)
    return {
        "backend": "keras",
        "images": n,
        "total_seconds": elapsed,
        "fps": n / elapsed if elapsed > 0 else 0,
        "ms_per_image": elapsed * 1000 / n if n else 0,
    }


def parse_args():
    p = argparse.ArgumentParser(description="Benchmark Keras/TFLite model speed")
    p.add_argument("--model-path", required=True)
    p.add_argument("--image-folder", required=True)
    p.add_argument("--max-images", type=int, default=500)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--out", default=None)
    return p.parse_args()


def main():
    args = parse_args()
    image_paths = collect_images(args.image_folder, args.max_images)
    if not image_paths:
        raise RuntimeError("No images found for benchmark")

    model_path = Path(args.model_path)
    if model_path.suffix.lower() == ".tflite":
        result = bench_tflite(str(model_path), image_paths)
    else:
        result = bench_keras(str(model_path), image_paths, args.batch_size)

    result["model_path"] = str(model_path)
    result["model_size_mb"] = model_path.stat().st_size / (1024 ** 2)
    for k, v in result.items():
        print(f"{k}: {v}")

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(result.keys()))
            writer.writeheader()
            writer.writerow(result)
        print(f"Saved benchmark CSV: {out}")


if __name__ == "__main__":
    main()
