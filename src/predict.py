from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import tensorflow as tf

from .preprocess import preprocess_image
from .tflite_utils import TFLiteBinaryClassifier


def parse_args():
    p = argparse.ArgumentParser(description="Predict one image with Keras/TFLite model")
    p.add_argument("--model-path", required=True)
    p.add_argument("--image", required=True)
    p.add_argument("--threshold", type=float, default=0.5)
    return p.parse_args()


def main():
    args = parse_args()
    path = Path(args.model_path)
    if not path.exists():
        raise FileNotFoundError(path)

    if path.suffix.lower() == ".tflite":
        clf = TFLiteBinaryClassifier(str(path))
        x = preprocess_image(args.image, clf.width, clf.height, clf.channels)
        prob_ok = clf.predict_prob_ok(x)
    else:
        model = tf.keras.models.load_model(path, compile=False)
        _, h, w, c = model.input_shape
        x = preprocess_image(args.image, int(w), int(h), int(c))
        prob_ok = float(np.asarray(model.predict(x, verbose=0)).reshape(-1)[0])

    label = "OK" if prob_ok >= args.threshold else "DEFECT"
    prob_def = 1.0 - prob_ok
    conf = prob_ok if label == "OK" else prob_def
    print(f"label={label}")
    print(f"confidence={conf:.4f}")
    print(f"prob_ok={prob_ok:.4f}")
    print(f"prob_def={prob_def:.4f}")


if __name__ == "__main__":
    main()
