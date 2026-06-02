from __future__ import annotations

import numpy as np
from PIL import Image


def preprocess_image(path: str, width: int, height: int, channels: int) -> np.ndarray:
    img = Image.open(path)
    if channels == 1:
        arr = np.array(img.convert("L").resize((width, height)), dtype=np.float32) / 255.0
        arr = arr[..., None]
    else:
        arr = np.array(img.convert("RGB").resize((width, height)), dtype=np.float32) / 255.0
    return arr[None, ...]


def preprocess_pil(img: Image.Image, width: int, height: int, channels: int) -> np.ndarray:
    if channels == 1:
        arr = np.array(img.convert("L").resize((width, height)), dtype=np.float32) / 255.0
        arr = arr[..., None]
    else:
        arr = np.array(img.convert("RGB").resize((width, height)), dtype=np.float32) / 255.0
    return arr[None, ...]
