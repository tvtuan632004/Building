# Research Pipeline

## Stage 1 — Dataset

Input folders:

```text
data/casting_data/casting_data/train/def_front
data/casting_data/casting_data/train/ok_front
data/casting_data/casting_data/test/def_front
data/casting_data/casting_data/test/ok_front
```

Class mapping is fixed:

```text
def_front = 0
ok_front  = 1
```

## Stage 2 — Preprocessing

| Model | Size | Channel |
|---|---:|---|
| CNN_G5 | 150x150 | grayscale |
| DenseNet121_G5 | 160x160 | RGB |
| InceptionV3_G5 | 128x128 | RGB |

All images are normalized with `rescale=1/255`.

## Stage 3 — Training

Each model uses:

- Binary cross-entropy
- Adam optimizer
- Batch size 32
- ModelCheckpoint
- EarlyStopping
- CSV/JSON history logging

## Stage 4 — Evaluation

Outputs:

- `metrics.json`
- `classification_report.txt`
- `confusion_matrix.png`
- `y_true.npy`
- `y_prob.npy`
- `y_pred.npy`

## Stage 5 — Export

Keras model is converted to `.tflite` with optional quantization.

## Stage 6 — Benchmark

Benchmark reports:

- Backend
- Model size
- FPS
- ms/image
- Number of images

## Stage 7 — Demo

Gradio demo loads `.tflite` or `.keras` models and compares all three predictions.
