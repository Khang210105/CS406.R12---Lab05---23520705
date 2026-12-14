# Hệ thống phát hiện tình trạng đeo khẩu trang bằng YOLO26s

Ứng dụng demo sử dụng mô hình **YOLO26s** để phát hiện và phân loại tình trạng đeo khẩu trang. Giao diện được xây dựng bằng Gradio, hỗ trợ tải ảnh, hiển thị kết quả dự đoán và đối chiếu với Ground Truth.

## 1. Chức năng

- Upload ảnh trực tiếp từ máy tính.
- Phát hiện 3 lớp:
  - `with_mask`: Đeo khẩu trang đúng cách.
  - `without_mask`: Không đeo khẩu trang.
  - `mask_weared_incorrect`: Đeo khẩu trang không đúng cách.
- Tùy chọn chế độ nhận diện 2 lớp hoặc 3 lớp.
- Điều chỉnh Confidence Threshold.
- Tự động tìm Ground Truth từ dataset dựa trên tên ảnh.
- Hiển thị ảnh dự đoán và ảnh Ground Truth.
- Thống kê số lượng đối tượng theo từng lớp.

## 2. Cấu trúc thư mục

```text
project/
├── app_upload_image_auto_gt.py
├── yolo/
│   └── runs/
│       └── mask_detection/
│           └── weights/
│               └── best.pt
└── MaskFaceDataset_YOLO/
    └── labels/
        ├── train/
        ├── val/
        └── test/
```

## 3. Cấu hình đường dẫn

Mở file `app_upload_image_auto_gt.py` và kiểm tra các biến:

```python
MODEL_PATH = Path("./yolo/runs/mask_detection/weights/best.pt")
DATASET_ROOT = Path("./MaskFaceDataset_YOLO")
LABEL_SPLIT = "test"
```

Trong đó:
- `MODEL_PATH`: Đường dẫn đến trọng số mô hình `best.pt`.
- `DATASET_ROOT`: Đường dẫn đến dataset.
- `LABEL_SPLIT`: Tập dữ liệu dùng để lấy Ground Truth (`train`, `val` hoặc `test`).

**Lưu ý:** Ảnh upload cần có tên trùng với ảnh trong dataset để hệ thống tìm được nhãn tương ứng.

Ví dụ, upload `maksssksksss3.png`, hệ thống sẽ tự tìm:

```text
MaskFaceDataset_YOLO/labels/test/maksssksksss3.txt
```

## 4. Cài đặt thư viện

Yêu cầu Python đã được cài đặt.

Chạy lệnh:

```bash
pip install ultralytics gradio opencv-python
```

## 5. Khởi chạy ứng dụng

Mở Terminal tại thư mục dự án và chạy:

```bash
python app_upload_image_auto_gt.py
```

Sau khi khởi chạy, truy cập địa chỉ:

```text
http://127.0.0.1:7860
```

Ứng dụng cũng được cấu hình `share=True`, cho phép Gradio tạo đường dẫn truy cập công khai tạm thời trong thời gian ứng dụng hoạt động.

## 6. Hướng dẫn sử dụng

1. Truy cập giao diện Gradio.
2. Upload ảnh cần kiểm tra.
3. Điều chỉnh Confidence Threshold (mặc định 0.4).
4. Chọn chế độ nhận diện 2 lớp hoặc 3 lớp.
5. Chờ mô hình xử lý và xem kết quả.

Giao diện cung cấp ba phần kết quả:

- **Kết quả dự đoán YOLO26s:** Ảnh với bounding box và nhãn dự đoán.
- **Ground Truth:** Ảnh với bounding box và nhãn thực tế.
- **Thống kê và đối chiếu:** Số lượng đối tượng dự đoán, số lượng Ground Truth và chênh lệch theo từng lớp.

## 7. Lưu ý

- Dataset cần có cấu trúc nhãn YOLO tương ứng với cấu hình trong code.
- Ground Truth được tự động đọc từ thư mục `labels`.
- Chức năng đối chiếu hiện tại so sánh số lượng đối tượng theo từng lớp, chưa tính IoU hoặc đánh giá độ khớp của từng bounding box.
- Cần cấu hình đúng đường dẫn mô hình và dataset trước khi chạy ứng dụng.

