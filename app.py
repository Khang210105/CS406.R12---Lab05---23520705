from pathlib import Path

import cv2
import gradio as gr
from ultralytics import YOLO

# ============================================================
# CẤU HÌNH ĐƯỜNG DẪN: sửa các giá trị này trực tiếp trong code
# ============================================================
MODEL_PATH = Path("./yolo/runs/mask_detection/weights/best.pt")
DATASET_ROOT = Path("./MaskFaceDataset_YOLO")
LABEL_SPLIT = "test"  # đổi thành "train" hoặc "val" nếu cần

# Tải mô hình
model = YOLO(str(MODEL_PATH))


def find_label_file(uploaded_image_path):
    """
    Lấy tên ảnh người dùng upload, sau đó tìm file nhãn tương ứng
    trong DATASET_ROOT/labels/LABEL_SPLIT.

    Ví dụ:
      Upload: maksssksksss3.png
      Nhãn:   ./MaskFaceDataset_YOLO/labels/test/maksssksksss3.txt
    """
    image_name = Path(uploaded_image_path).stem
    label_path = DATASET_ROOT / "labels" / LABEL_SPLIT / f"{image_name}.txt"
    return label_path


def draw_ground_truth(image_bgr, label_path, mode_2_classes):
    """Vẽ nhãn Ground Truth lên bản sao ảnh BGR gốc."""
    gt_image = image_bgr.copy()
    names = model.names
    gt_counts = {name: 0 for name in names.values()}
    errors = []

    if not label_path.is_file():
        return gt_image, gt_counts, [
            f"Không tìm thấy file Ground Truth: {label_path}"
        ]

    height, width = gt_image.shape[:2]
    lines = label_path.read_text(encoding="utf-8").splitlines()

    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue

        parts = line.split()
        if len(parts) != 5:
            errors.append(
                f"Dòng {line_number}: cần 5 giá trị "
                "(class_id x_center y_center width height)."
            )
            continue

        try:
            class_id = int(parts[0])
            x_center, y_center, box_width, box_height = map(float, parts[1:])
        except ValueError:
            errors.append(f"Dòng {line_number}: dữ liệu không hợp lệ.")
            continue

        if class_id not in names:
            errors.append(f"Dòng {line_number}: class_id {class_id} không tồn tại.")
            continue

        if mode_2_classes and class_id not in (1, 2):
            continue

        if not all(0 <= value <= 1 for value in
                   (x_center, y_center, box_width, box_height)):
            errors.append(f"Dòng {line_number}: tọa độ phải nằm trong khoảng 0–1.")
            continue

        x1 = int((x_center - box_width / 2) * width)
        y1 = int((y_center - box_height / 2) * height)
        x2 = int((x_center + box_width / 2) * width)
        y2 = int((y_center + box_height / 2) * height)

        x1, x2 = max(0, x1), min(width - 1, x2)
        y1, y2 = max(0, y1), min(height - 1, y2)

        class_name = names[class_id]
        gt_counts[class_name] += 1

        # Ảnh đang ở BGR nên màu xanh lá là (0, 255, 0)
        cv2.rectangle(gt_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            gt_image,
            f"GT: {class_name}",
            (x1, max(y1 - 8, 18)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

    return gt_image, gt_counts, errors


def detect_mask(uploaded_image_path, conf_threshold, mode_2_classes):
    if uploaded_image_path is None:
        return None, None, "Vui lòng tải ảnh lên."

    image_bgr = cv2.imread(str(uploaded_image_path))
    if image_bgr is None:
        return None, None, "Không thể đọc ảnh được tải lên."

    # Chỉ dự đoán các lớp được chọn
    selected_classes = [1, 2] if mode_2_classes else [0, 1, 2]

    results = model.predict(
        source=image_bgr,
        imgsz=800,
        conf=conf_threshold,
        classes=selected_classes,
        verbose=False
    )

    # Ultralytics Results.plot() trả ảnh dạng BGR.
    # Chuyển sang RGB đúng một lần vì Gradio hiển thị ảnh theo RGB.
    predicted_bgr = results[0].plot()
    predicted_rgb = cv2.cvtColor(predicted_bgr, cv2.COLOR_BGR2RGB)

    # Đọc Ground Truth tự động theo tên file ảnh được upload
    label_path = find_label_file(uploaded_image_path)
    gt_bgr, gt_counts, gt_errors = draw_ground_truth(
        image_bgr, label_path, mode_2_classes
    )
    gt_rgb = cv2.cvtColor(gt_bgr, cv2.COLOR_BGR2RGB)

    # Thống kê số lượng dự đoán
    names = model.names
    predicted_counts = {name: 0 for name in names.values()}
    for class_id in results[0].boxes.cls.tolist():
        predicted_counts[names[int(class_id)]] += 1

    summary = [
        f"Ảnh: {Path(uploaded_image_path).name}",
        f"Ground Truth: {label_path}",
        f"Tổng đối tượng dự đoán: {len(results[0].boxes)}",
        f"Tổng đối tượng Ground Truth: {sum(gt_counts.values())}",
        "",
        "Đối chiếu số lượng theo lớp:"
    ]

    for class_id, class_name in names.items():
        if mode_2_classes and class_id not in selected_classes:
            continue

        pred_count = predicted_counts[class_name]
        gt_count = gt_counts[class_name]
        summary.append(
            f"- {class_name}: Dự đoán = {pred_count} | "
            f"Ground Truth = {gt_count} | "
            f"Chênh lệch = {pred_count - gt_count:+d}"
        )

    if gt_errors:
        summary.append("\nThông báo Ground Truth:")
        summary.extend(gt_errors)

    return predicted_rgb, gt_rgb, "\n".join(summary)


# ============================================================
# GIAO DIỆN: người dùng chỉ cần upload ảnh
# ============================================================
demo = gr.Interface(
    fn=detect_mask,
    inputs=[
        gr.Image(
            type="filepath",
            label="Tải ảnh lên (Upload Image)"
        ),
        gr.Slider(
            minimum=0.1,
            maximum=0.9,
            value=0.4,
            step=0.05,
            label="Ngưỡng tin cậy (Confidence Threshold)"
        ),
        gr.Checkbox(
            value=True,
            label="Chỉ hiển thị 2 lớp theo đề bài (with_mask & without_mask)"
        )
    ],
    outputs=[
        gr.Image(type="numpy", label="Kết quả dự đoán YOLO26s"),
        gr.Image(type="numpy", label="Ground Truth (nhãn thực tế)"),
        gr.Textbox(label="Thống kê và đối chiếu", lines=10)
    ],
    title="Hệ thống Phát hiện Tình trạng Đeo Khẩu Trang (YOLO26s)",
    description=(
        "Upload ảnh có tên file trùng với ảnh trong tập dữ liệu. "
        "Ứng dụng tự tìm nhãn tương ứng trong thư mục labels."
    )
)

if __name__ == "__main__":
    demo.launch(share=True)
