# Casting Defect Detection — Local Research Pipeline

Pipeline local thay thế notebook Colab cho bài toán phân loại ảnh casting (Sản phẩm đúc công nghiệp):

- `0 = def_front` / Defective (Hàng lỗi)
- `1 = ok_front` / OK (Hàng đạt chuẩn)

## 1. Cài đặt môi trường

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
```

## 2. Chuẩn bị dataset (Tải tự động)

Dự án đã tích hợp script tự động tải dữ liệu từ Kaggle thông qua `kagglehub` và sắp xếp vào đúng thư mục yêu cầu. Bạn chỉ cần chạy script:

```bash
python download.py
```

Dữ liệu sẽ được tự động tải về và lưu theo đúng cấu trúc chuẩn của dự án:
```text
data/casting_data/casting_data/
├── train/
│   ├── def_front/
│   └── ok_front/
└── test/
    ├── def_front/
    └── ok_front/
```

## 3. Huấn luyện mô hình (Train)

Bạn có thể huấn luyện các kiến trúc mô hình khác nhau (CNN cơ bản, DenseNet121, InceptionV3) bằng các lệnh sau:

```bash
python -m src.train --model cnn_g5
python -m src.train --model densenet121_g5
python -m src.train --model inceptionv3_g5
```
Kết quả (trọng số tốt nhất) của quá trình huấn luyện sẽ được lưu tại thư mục `artifacts/<tên-model>/best.keras`.

## 4. Đánh giá (Evaluate)

Đánh giá tổng quan độ chính xác, Precision, Recall của mô hình trên tập kiểm thử (Test set):

```bash
python -m src.evaluate --model densenet121_g5 --model-path artifacts/densenet121_g5/best.keras
```

## 5. Chuyển đổi TFLite (Convert TFLite)

Để tối ưu mô hình, làm nhẹ dung lượng để chuẩn bị cho việc triển khai (deployment):

```bash
python -m src.export_tflite --model-path artifacts/densenet121_g5/best.keras --out artifacts/densenet121_g5/densenet121_g5.tflite
```

## 6. Dự đoán trên ảnh đơn (Predict)

Chẩn đoán thử 1 hình ảnh độc lập (có thể sử dụng trực tiếp file `.keras` hoặc `.tflite`):

```bash
python -m src.predict --model-path artifacts/densenet121_g5/best.keras --image data/casting_data/casting_data/test/def_front/cast_def_0_1059.jpeg
```

## 7. Chạy giao diện Web trực quan (Gradio Demo)

Khởi động giao diện web cục bộ để dễ dàng upload ảnh và theo dõi kết quả:

```bash
# Lưu ý: Yêu cầu các mô hình đã được convert sang định dạng .tflite
python -m src.app_gradio --cnn artifacts/cnn_g5/cnn_g5.tflite --densenet artifacts/densenet121_g5/densenet121_g5.tflite --inception artifacts/inceptionv3_g5/inceptionv3_g5.tflite
```
