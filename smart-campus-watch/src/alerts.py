"""
alerts.py
Centralized alert generation, logging, and frame-saving for
Smart Campus Watch (PPE violations, unattended objects, overcrowding).
"""

import os
import csv
import time
from datetime import datetime
import cv2


class AlertLogger:
    def __init__(self, log_dir: str = "outputs/logs", alert_frame_dir: str = "outputs/alerts"):
        self.log_dir = log_dir
        self.alert_frame_dir = alert_frame_dir
        os.makedirs(self.log_dir, exist_ok=True)
        os.makedirs(self.alert_frame_dir, exist_ok=True)

        self.log_path = os.path.join(self.log_dir, "alerts.csv")
        if not os.path.exists(self.log_path):
            with open(self.log_path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["timestamp", "alert_type", "details", "frame_path"])

    def log(self, alert_type: str, details: str, frame=None) -> str:
        """
        Log an alert event. Optionally save the triggering frame as an image.

        Args:
            alert_type: e.g. "PPE_VIOLATION", "UNATTENDED_OBJECT", "OVERCROWDING"
            details: Human-readable description
            frame: Optional numpy frame to save as evidence

        Returns:
            Path to saved frame (or empty string if no frame given)
        """
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        frame_path = ""

        if frame is not None:
            fname = f"{alert_type}_{int(time.time())}.jpg"
            frame_path = os.path.join(self.alert_frame_dir, fname)
            cv2.imwrite(frame_path, frame)

        with open(self.log_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([timestamp, alert_type, details, frame_path])

        return frame_path

    def recent_alerts(self, limit: int = 20):
        """Return the most recent `limit` alerts for dashboard display."""
        if not os.path.exists(self.log_path):
            return []
        with open(self.log_path, "r") as f:
            rows = list(csv.reader(f))[1:]  # skip header
        return list(reversed(rows[-limit:]))
