import os
import random
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

# ================= CẤU HÌNH ĐƯỜNG DẪN =================
INPUT_DIR = Path("./MaskFaceDataset")
IMAGES_DIR = INPUT_DIR / "images"
LABELS_DIR = INPUT_DIR / "annotations"

OUTPUT_DIR = Path("./MaskFaceDataset_YOLO")
SPLIT_RATIOS = (0.8, 0.1, 0.1)  # Train, Val, Test
RANDOM_SEED = 42
# ======================================================

def get_all_classes(labels_dir):
    """Tự động quét tất cả các file XML để lấy danh sách tên class."""
    classes = set()
    for xml_file in labels_dir.glob("*.xml"):
        tree = ET.parse(xml_file)
        root = tree.getroot()
        for obj in root.findall("object"):
            name = obj.find("name").text.strip()
            classes.add(name)
    return sorted(list(classes))

def convert_bbox_to_yolo(size, box):
    """Chuyển đổi tọa độ (xmin, ymin, xmax, ymax) sang chuẩn YOLO."""
    dw = 1.0 / size[0]
    dh = 1.0 / size[1]
    x_center = (box[0] + box[2]) / 2.0 * dw
    y_center = (box[1] + box[3]) / 2.0 * dh
    w = (box[2] - box[0]) * dw
    h = (box[3] - box[1]) * dh
    return x_center, y_center, w, h

def convert_xml_to_txt(xml_path, txt_path, class_to_id):
    """Đọc file XML và xuất ra file TXT định dạng YOLO."""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    
    size = root.find("size")
    img_w = int(size.find("width").text)
    img_h = int(size.find("height").text)
    
    yolo_lines = []
    for obj in root.findall("object"):
        cls_name = obj.find("name").text.strip()
        if cls_name not in class_to_id:
            continue
        cls_id = class_to_id[cls_name]
        
        bndbox = obj.find("bndbox")
        xmin = float(bndbox.find("xmin").text)
        ymin = float(bndbox.find("ymin").text)
        xmax = float(bndbox.find("xmax").text)
        ymax = float(bndbox.find("ymax").text)
        
        xc, yc, w, h = convert_bbox_to_yolo((img_w, img_h), (xmin, ymin, xmax, ymax))
        yolo_lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")
        
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(yolo_lines))

def main():
    # 1. Lấy danh sách class
    classes = get_all_classes(LABELS_DIR)
    class_to_id = {cls_name: idx for idx, cls_name in enumerate(classes)}
    print(f"Tìm thấy {len(classes)} lớp: {class_to_id}")

    # 2. Ghép cặp ảnh và file XML tương ứng
    image_extensions = {".png"}
    pairs = []
    for img_path in IMAGES_DIR.iterdir():
        if img_path.suffix.lower() in image_extensions:
            xml_path = LABELS_DIR / f"{img_path.stem}.xml"
            if xml_path.exists():
                pairs.append((img_path, xml_path))

    print(f"Tổng số cặp ảnh & label hợp lệ: {len(pairs)}")

    # 3. Xáo trộn và chia tập theo tỷ lệ 8:1:1
    random.seed(RANDOM_SEED)
    random.shuffle(pairs)
    
    total = len(pairs)
    train_end = int(total * SPLIT_RATIOS[0])
    val_end = train_end + int(total * SPLIT_RATIOS[1])
    
    splits = {
        "train": pairs[:train_end],
        "val": pairs[train_end:val_end],
        "test": pairs[val_end:]
    }

    # 4. Tạo thư mục và copy ảnh + ghi file label YOLO
    for split_name, split_pairs in splits.items():
        img_out_dir = OUTPUT_DIR / "images" / split_name
        lbl_out_dir = OUTPUT_DIR / "labels" / split_name
        img_out_dir.mkdir(parents=True, exist_ok=True)
        lbl_out_dir.mkdir(parents=True, exist_ok=True)
        
        for img_path, xml_path in split_pairs:
            # Copy ảnh
            shutil.copy2(img_path, img_out_dir / img_path.name)
            # Chuyển đổi và lưu label .txt
            txt_path = lbl_out_dir / f"{img_path.stem}.txt"
            convert_xml_to_txt(xml_path, txt_path, class_to_id)
            
        print(f"Tập {split_name}: {len(split_pairs)} ảnh")

    # 5. Tự động tạo file data.yaml
    yaml_path = OUTPUT_DIR / "data.yaml"
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(f"path: {OUTPUT_DIR.resolve()}\n")
        f.write("train: images/train\n")
        f.write("val: images/val\n")
        f.write("test: images/test\n\n")
        f.write(f"nc: {len(classes)}\n")
        f.write("names:\n")
        for idx, cls_name in enumerate(classes):
            f.write(f"  {idx}: {cls_name}\n")
            
    print(f"Hoàn tất! File cấu hình đã được lưu tại: {yaml_path}")

if __name__ == "__main__":
    main()