from __future__ import annotations

import argparse
from pathlib import Path
import tensorflow as tf


def parse_args():
    p = argparse.ArgumentParser(description="Export Keras model to TFLite")
    p.add_argument("--model-path", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--quantize", choices=["none", "dynamic", "float16"], default="dynamic")
    return p.parse_args()


def main():
    args = parse_args()
    model_path = Path(args.model_path)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    model = tf.keras.models.load_model(model_path, compile=False)
    converter = tf.lite.TFLiteConverter.from_keras_model(model)

    if args.quantize == "dynamic":
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
    elif args.quantize == "float16":
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_types = [tf.float16]

    tflite_model = converter.convert()
    out_path.write_bytes(tflite_model)

    src_mb = model_path.stat().st_size / (1024 ** 2)
    out_mb = out_path.stat().st_size / (1024 ** 2)
    print(f"Saved: {out_path}")
    print(f"Keras : {src_mb:.2f} MB")
    print(f"TFLite: {out_mb:.2f} MB")
    if src_mb > 0:
        print(f"Reduction: {(1 - out_mb / src_mb) * 100:.1f}%")


if __name__ == "__main__":
    main()
