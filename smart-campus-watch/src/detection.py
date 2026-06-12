"""
detection.py
Wrapper around Ultralytics YOLOv8 for Smart Campus Watch.
Handles model loading and frame-level inference.
"""

from ultralytics import YOLO
import numpy as np


class Detector:
    def __init__(self, weights_path: str = "models/best.pt", conf: float = 0.4, device: str = "cpu"):
        """
        Args:
            weights_path: Path to YOLO weights (.pt or .onnx)
            conf: Confidence threshold for detections
            device: 'cpu' or 'cuda'
        """
        self.model = YOLO(weights_path)
        self.conf = conf
        self.device = device

    def predict(self, frame: np.ndarray):
        """
        Run inference on a single frame.

        Returns:
            List of detections: [{"box": (x1,y1,x2,y2), "cls": str, "conf": float}, ...]
        """
        results = self.model.predict(frame, conf=self.conf, device=self.device, verbose=False)
        detections = []

        for r in results:
            for box in r.boxes:
                xyxy = box.xyxy[0].cpu().numpy().astype(int)
                cls_id = int(box.cls[0])
                conf_score = float(box.conf[0])
                cls_name = self.model.names[cls_id]

                detections.append({
                    "box": tuple(xyxy),
                    "cls": cls_name,
                    "conf": conf_score
                })

        return detections

    def annotate(self, frame: np.ndarray, detections: list, color=(0, 255, 0)):
        """Draw bounding boxes + labels on frame (returns new frame)."""
        import cv2
        out = frame.copy()
        for det in detections:
            x1, y1, x2, y2 = det["box"]
            label = f"{det['cls']} {det['conf']:.2f}"
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
            cv2.putText(out, label, (x1, max(y1 - 8, 0)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        return out
