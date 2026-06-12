"""
train.py
Train a YOLOv8 model on the Smart Campus Watch dataset.

Usage:
    python scripts/train.py --data configs/data.yaml --epochs 50 --model yolov8n.pt
"""

import argparse
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description="Train YOLOv8 for Smart Campus Watch")
    parser.add_argument("--data", type=str, default="configs/data.yaml", help="Path to data.yaml")
    parser.add_argument("--model", type=str, default="yolov8n.pt", help="Base model (n/s/m for CPU-friendly)")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--project", type=str, default="runs/train")
    parser.add_argument("--name", type=str, default="smart_campus_watch")
    args = parser.parse_args()

    model = YOLO(args.model)

    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=args.project,
        name=args.name,
        patience=15,           # early stopping to avoid overfitting
        augment=True,
    )

    print(f"\n✅ Training complete. Best weights saved to: {args.project}/{args.name}/weights/best.pt")
    print("   Copy this to models/best.pt for use in the dashboard.")


if __name__ == "__main__":
    main()
