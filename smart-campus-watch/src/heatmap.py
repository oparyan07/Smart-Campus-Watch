"""
heatmap.py
Generates a cumulative crowd-density heatmap from person detections
across video frames using OpenCV.
"""

import numpy as np
import cv2


class CrowdHeatmap:
    def __init__(self, frame_shape, decay: float = 0.98):
        """
        Args:
            frame_shape: (height, width) of input frames
            decay: Decay factor applied each frame so older activity fades (0-1)
        """
        h, w = frame_shape[:2]
        self.accumulator = np.zeros((h, w), dtype=np.float32)
        self.decay = decay

    def update(self, detections: list, target_cls: str = "person", radius: int = 40):
        """Add a Gaussian blob at each detected person's centroid."""
        self.accumulator *= self.decay

        for det in detections:
            if det["cls"] != target_cls:
                continue
            x1, y1, x2, y2 = det["box"]
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

            mask = np.zeros_like(self.accumulator)
            cv2.circle(mask, (cx, cy), radius, 1.0, -1)
            mask = cv2.GaussianBlur(mask, (radius * 2 + 1, radius * 2 + 1), 0)
            self.accumulator += mask

    def render(self, frame: np.ndarray, alpha: float = 0.5):
        """Overlay the heatmap on the given frame and return the blended image."""
        norm = cv2.normalize(self.accumulator, None, 0, 255, cv2.NORM_MINMAX)
        norm = norm.astype(np.uint8)
        heatmap_color = cv2.applyColorMap(norm, cv2.COLORMAP_JET)
        return cv2.addWeighted(frame, 1 - alpha, heatmap_color, alpha, 0)

    def density_score(self) -> float:
        """Return a single scalar representing overall congestion (0-100)."""
        max_val = self.accumulator.max()
        if max_val == 0:
            return 0.0
        return float(min(100.0, (self.accumulator.mean() / max_val) * 100 * 10))
