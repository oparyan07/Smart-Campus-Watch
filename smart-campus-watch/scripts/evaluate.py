"""
evaluate.py
Evaluate a trained YOLOv8 model and report Precision, Recall, F1, and mAP.

Usage:
    python scripts/evaluate.py --weights models/best.pt --data configs/data.yaml
"""

import argparse
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description="Evaluate Smart Campus Watch model")
    parser.add_argument("--weights", type=str, default="models/best.pt")
    parser.add_argument("--data", type=str, default="configs/data.yaml")
    parser.add_argument("--split", type=str, default="val", choices=["val", "test"])
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    model = YOLO(args.weights)
    metrics = model.val(data=args.data, split=args.split, device=args.device)

    precision = metrics.box.mp        # mean precision
    recall = metrics.box.mr           # mean recall
    map50 = metrics.box.map50         # mAP@0.5
    map50_95 = metrics.box.map        # mAP@0.5:0.95

    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    print("\n===== Evaluation Report =====")
    print(f"Precision   : {precision:.4f}")
    print(f"Recall      : {recall:.4f}")
    print(f"F1 Score    : {f1:.4f}")
    print(f"mAP@0.5     : {map50:.4f}")
    print(f"mAP@0.5:0.95: {map50_95:.4f}")
    print("==============================\n")

    # Save report to outputs/logs
    import os, csv, datetime
    os.makedirs("outputs/logs", exist_ok=True)
    report_path = "outputs/logs/evaluation_report.csv"
    write_header = not os.path.exists(report_path)
    with open(report_path, "a", newline="") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(["timestamp", "weights", "precision", "recall", "f1", "map50", "map50_95"])
        writer.writerow([datetime.datetime.now().isoformat(), args.weights,
                          precision, recall, f1, map50, map50_95])

    print(f"📄 Report appended to {report_path}")


if __name__ == "__main__":
    main()
