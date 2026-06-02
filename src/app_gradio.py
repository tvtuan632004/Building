from __future__ import annotations

import argparse
import time
from pathlib import Path
import numpy as np
import gradio as gr
import tensorflow as tf

from .preprocess import preprocess_pil
from .tflite_utils import TFLiteBinaryClassifier

CLASS_NAMES = {0: "DEFECT", 1: "OK"}
THRESHOLD = 0.5


class ModelRunner:
    def __init__(self, name: str, path: str):
        self.name = name
        self.path = path
        self.kind = "missing"
        self.model = None
        self.width = 150
        self.height = 150
        self.channels = 1
        self.error = ""
        self.load()

    def load(self):
        if not self.path or not Path(self.path).exists():
            self.error = f"Model file not found: {self.path}"
            return
        try:
            if self.path.lower().endswith(".tflite"):
                self.model = TFLiteBinaryClassifier(self.path)
                self.kind = "tflite"
                self.width = self.model.width
                self.height = self.model.height
                self.channels = self.model.channels
            else:
                self.model = tf.keras.models.load_model(self.path, compile=False)
                self.kind = "keras"
                _, h, w, c = self.model.input_shape
                self.width, self.height, self.channels = int(w), int(h), int(c)
        except Exception as e:
            self.error = repr(e)
            self.kind = "error"

    def predict(self, img):
        if self.model is None:
            return {"name": self.name, "label": "ERROR", "conf": 0.0, "ok": 0.5, "def": 0.5, "ms": 0.0, "err": self.error}
        x = preprocess_pil(img, self.width, self.height, self.channels)
        t0 = time.perf_counter()
        if self.kind == "tflite":
            prob_ok = self.model.predict_prob_ok(x)
        else:
            prob_ok = float(np.asarray(self.model.predict(x, verbose=0)).reshape(-1)[0])
        ms = (time.perf_counter() - t0) * 1000
        label = "OK" if prob_ok >= THRESHOLD else "DEFECT"
        prob_def = 1.0 - prob_ok
        conf = prob_ok if label == "OK" else prob_def
        return {"name": self.name, "label": label, "conf": conf, "ok": prob_ok, "def": prob_def, "ms": ms, "err": ""}


def build_table(results):
    rows = []
    for r in results:
        rows.append([r["name"], r["label"], f'{r["conf"]*100:.2f}%', f'{r["ok"]*100:.2f}%', f'{r["def"]*100:.2f}%', f'{r["ms"]:.2f} ms'])
    return rows


def make_app(runners):
    def predict_all(img):
        if img is None:
            return [], "Upload image trước đã."
        results = [r.predict(img) for r in runners]
        detail = "\n".join([f"{x['name']}: {x['label']} | conf={x['conf']*100:.2f}% | {x['ms']:.2f} ms" for x in results])
        return build_table(results), detail

    with gr.Blocks(title="Casting Defect Detection") as demo:
        gr.Markdown("# Casting Defect Detection — CNN_G5 / DenseNet121_G5 / InceptionV3_G5")
        gr.Markdown("Binary classification: `DEFECT` vs `OK`.")
        with gr.Row():
            img = gr.Image(type="pil", label="Casting image")
            with gr.Column():
                btn = gr.Button("Analyze", variant="primary")
                table = gr.Dataframe(headers=["Model", "Prediction", "Confidence", "P(OK)", "P(DEFECT)", "Latency"], label="Results")
                detail = gr.Textbox(label="Details", lines=6)
        btn.click(predict_all, inputs=[img], outputs=[table, detail])
        img.change(predict_all, inputs=[img], outputs=[table, detail])
    return demo


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--cnn", default="artifacts/cnn_g5/cnn_g5.tflite")
    p.add_argument("--densenet", default="artifacts/densenet121_g5/densenet121_g5.tflite")
    p.add_argument("--inception", default="artifacts/inceptionv3_g5/inceptionv3_g5.tflite")
    p.add_argument("--server-name", default="127.0.0.1")
    p.add_argument("--port", type=int, default=7860)
    return p.parse_args()


def main():
    args = parse_args()
    runners = [
        ModelRunner("CNN_G5", args.cnn),
        ModelRunner("DenseNet121_G5", args.densenet),
        ModelRunner("InceptionV3_G5", args.inception),
    ]
    make_app(runners).launch(server_name=args.server_name, server_port=args.port)


if __name__ == "__main__":
    main()
