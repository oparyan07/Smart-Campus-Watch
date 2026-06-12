"""
export_model.py
Export a trained YOLOv8 model to ONNX or OpenVINO format for
optimized CPU-only edge inference.

Usage:
    python scripts/export_model.py --weights models/best.pt --format onnx
    python scripts/export_model.py --weights models/best.pt --format openvino
"""

import argparse
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description="Export model for edge deployment")
    parser.add_argument("--weights", type=str, default="models/best.pt")
    parser.add_argument("--format", type=str, default="onnx", choices=["onnx", "openvino", "torchscript"])
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--half", action="store_true", help="Use FP16 (GPU only, skip for CPU)")
    args = parser.parse_args()

    model = YOLO(args.weights)
    export_path = model.export(format=args.format, imgsz=args.imgsz, half=args.half)

    print(f"\n✅ Model exported to: {export_path}")
    print("   Use this path in src/detection.py for CPU-optimized inference.")


if __name__ == "__main__":
    main()
