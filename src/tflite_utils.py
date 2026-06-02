from __future__ import annotations

import numpy as np
import tensorflow as tf


def _is_float(dtype) -> bool:
    try:
        return np.issubdtype(np.dtype(dtype), np.floating)
    except Exception:
        return True


def _quant_params(detail: dict) -> tuple[float, int]:
    qp = detail.get("quantization_parameters", {})
    scales = qp.get("scales", [])
    zps = qp.get("zero_points", [])
    if len(scales) and float(scales[0]) != 0.0:
        return float(scales[0]), int(zps[0]) if len(zps) else 0
    q = detail.get("quantization", (0.0, 0))
    if q and float(q[0]) != 0.0:
        return float(q[0]), int(q[1])
    return 1.0, 0


class TFLiteBinaryClassifier:
    def __init__(self, model_path: str):
        self.interpreter = tf.lite.Interpreter(model_path=model_path)
        self.interpreter.allocate_tensors()
        self.input_detail = self.interpreter.get_input_details()[0]
        self.output_detail = self.interpreter.get_output_details()[0]
        shape = self.input_detail["shape"]
        self.height = int(shape[1])
        self.width = int(shape[2])
        self.channels = int(shape[3])

    def predict_prob_ok(self, x_float32: np.ndarray) -> float:
        inp_dtype = self.input_detail["dtype"]
        if _is_float(inp_dtype):
            tensor = x_float32.astype(inp_dtype)
        else:
            scale, zp = _quant_params(self.input_detail)
            info = np.iinfo(inp_dtype)
            tensor = np.clip(x_float32 / scale + zp, info.min, info.max).astype(inp_dtype)

        self.interpreter.set_tensor(self.input_detail["index"], tensor)
        self.interpreter.invoke()
        raw = self.interpreter.get_tensor(self.output_detail["index"])

        out_dtype = self.output_detail["dtype"]
        if not _is_float(out_dtype):
            scale, zp = _quant_params(self.output_detail)
            raw = (raw.astype(np.float32) - zp) * scale

        raw = raw.astype(np.float32).reshape(-1)
        if len(raw) == 1:
            prob_ok = float(raw[0])
        elif len(raw) == 2:
            if raw.min() < 0 or raw.max() > 1.01:
                e = np.exp(raw - raw.max())
                raw = e / e.sum()
            prob_ok = float(raw[1])
        else:
            prob_ok = 1.0 if int(np.argmax(raw)) == 1 else 0.0
        return float(np.clip(prob_ok, 0.0, 1.0))
