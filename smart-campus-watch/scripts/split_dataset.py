"""
split_dataset.py
Splits a YOLO-format annotated dataset (images + labels) into
train/val/test sets, and optionally applies augmentation to the
training set using Albumentations.

Expected input structure (e.g., exported from Roboflow/CVAT):
    data/annotated/
        images/
            img1.jpg, img2.jpg, ...
        labels/
            img1.txt, img2.txt, ...   (YOLO format: class x_center y_center w h)

Output structure (created under data/processed/):
    train/images, train/labels
    val/images,   val/labels
    test/images,  test/labels

Usage:
    python scripts/split_dataset.py --src data/annotated --dst data/processed \
        --train 0.7 --val 0.2 --test 0.1 --augment
"""

import argparse
import os
import shutil
import random

try:
    import albumentations as A
    import cv2
    AUGMENTATION_AVAILABLE = True
except ImportError:
    AUGMENTATION_AVAILABLE = False


def get_augmentation_pipeline():
    """Bounding-box-aware augmentation pipeline."""
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.RandomBrightnessContrast(p=0.3),
        A.MotionBlur(blur_limit=5, p=0.2),
        A.RandomRain(p=0.1),
        A.HueSaturationValue(p=0.2),
    ], bbox_params=A.BboxParams(format="yolo", label_fields=["class_labels"]))


def read_yolo_labels(label_path):
    boxes, classes = [], []
    if not os.path.exists(label_path):
        return boxes, classes
    with open(label_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 5:
                cls, x, y, w, h = parts
                classes.append(int(cls))
                boxes.append([float(x), float(y), float(w), float(h)])
    return boxes, classes


def write_yolo_labels(label_path, boxes, classes):
    with open(label_path, "w") as f:
        for cls, box in zip(classes, boxes):
            f.write(f"{cls} {' '.join(f'{v:.6f}' for v in box)}\n")


def split_and_copy(image_files, src_images, src_labels, dst_root, split_name):
    img_dst = os.path.join(dst_root, split_name, "images")
    lbl_dst = os.path.join(dst_root, split_name, "labels")
    os.makedirs(img_dst, exist_ok=True)
    os.makedirs(lbl_dst, exist_ok=True)

    for img_file in image_files:
        base = os.path.splitext(img_file)[0]
        shutil.copy(os.path.join(src_images, img_file), os.path.join(img_dst, img_file))

        label_file = base + ".txt"
        src_label_path = os.path.join(src_labels, label_file)
        if os.path.exists(src_label_path):
            shutil.copy(src_label_path, os.path.join(lbl_dst, label_file))
        else:
            open(os.path.join(lbl_dst, label_file), "w").close()  # empty label (background)


def augment_training_set(dst_root, multiplier=2):
    """Generate additional augmented copies of the training set."""
    if not AUGMENTATION_AVAILABLE:
        print("⚠️  albumentations/opencv not installed — skipping augmentation.")
        return

    img_dir = os.path.join(dst_root, "train", "images")
    lbl_dir = os.path.join(dst_root, "train", "labels")
    pipeline = get_augmentation_pipeline()

    image_files = [f for f in os.listdir(img_dir) if f.lower().endswith((".jpg", ".png", ".jpeg"))]

    for img_file in image_files:
        base, ext = os.path.splitext(img_file)
        img_path = os.path.join(img_dir, img_file)
        label_path = os.path.join(lbl_dir, base + ".txt")

        image = cv2.imread(img_path)
        boxes, classes = read_yolo_labels(label_path)

        for i in range(multiplier):
            if boxes:
                augmented = pipeline(image=image, bboxes=boxes, class_labels=classes)
                aug_img, aug_boxes, aug_classes = augmented["image"], augmented["bboxes"], augmented["class_labels"]
            else:
                augmented = A.Compose([A.HorizontalFlip(p=0.5), A.RandomBrightnessContrast(p=0.3)])(image=image)
                aug_img, aug_boxes, aug_classes = augmented["image"], [], []

            aug_name = f"{base}_aug{i}{ext}"
            cv2.imwrite(os.path.join(img_dir, aug_name), aug_img)
            write_yolo_labels(os.path.join(lbl_dir, f"{base}_aug{i}.txt"), aug_boxes, aug_classes)

    print(f"✅ Augmentation complete. Training set expanded by ~{multiplier}x.")


def main():
    parser = argparse.ArgumentParser(description="Split dataset into train/val/test")
    parser.add_argument("--src", type=str, default="data/annotated")
    parser.add_argument("--dst", type=str, default="data/processed")
    parser.add_argument("--train", type=float, default=0.7)
    parser.add_argument("--val", type=float, default=0.2)
    parser.add_argument("--test", type=float, default=0.1)
    parser.add_argument("--augment", action="store_true", help="Apply augmentation to train set")
    parser.add_argument("--aug_multiplier", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    assert abs(args.train + args.val + args.test - 1.0) < 1e-6, "Splits must sum to 1.0"

    src_images = os.path.join(args.src, "images")
    src_labels = os.path.join(args.src, "labels")

    image_files = [f for f in os.listdir(src_images) if f.lower().endswith((".jpg", ".png", ".jpeg"))]
    random.seed(args.seed)
    random.shuffle(image_files)

    n = len(image_files)
    n_train = int(n * args.train)
    n_val = int(n * args.val)

    train_files = image_files[:n_train]
    val_files = image_files[n_train:n_train + n_val]
    test_files = image_files[n_train + n_val:]

    print(f"Total images: {n} | Train: {len(train_files)} | Val: {len(val_files)} | Test: {len(test_files)}")

    split_and_copy(train_files, src_images, src_labels, args.dst, "train")
    split_and_copy(val_files, src_images, src_labels, args.dst, "val")
    split_and_copy(test_files, src_images, src_labels, args.dst, "test")

    if args.augment:
        augment_training_set(args.dst, multiplier=args.aug_multiplier)

    print(f"\n✅ Dataset split complete. Output at: {args.dst}")
    print("   Update configs/data.yaml 'path' if needed, then run scripts/train.py")


if __name__ == "__main__":
    main()
