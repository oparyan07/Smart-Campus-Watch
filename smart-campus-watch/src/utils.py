"""
utils.py
Shared helper functions used across modules.
"""

import cv2
import numpy as np


def resize_frame(frame: np.ndarray, max_width: int = 960) -> np.ndarray:
    """Resize a frame down to max_width while preserving aspect ratio (for CPU speed)."""
    h, w = frame.shape[:2]
    if w <= max_width:
        return frame
    scale = max_width / w
    return cv2.resize(frame, (int(w * scale), int(h * scale)))


def draw_text_panel(frame: np.ndarray, lines: list, origin=(10, 30), line_height: int = 25):
    """Draw a semi-transparent info panel with multiple lines of text."""
    overlay = frame.copy()
    panel_height = line_height * len(lines) + 10
    panel_width = 320

    cv2.rectangle(overlay, (origin[0] - 5, origin[1] - 25),
                   (origin[0] + panel_width, origin[1] - 25 + panel_height),
                   (0, 0, 0), -1)
    frame = cv2.addWeighted(overlay, 0.5, frame, 0.5, 0)

    for i, line in enumerate(lines):
        y = origin[1] + i * line_height
        cv2.putText(frame, line, (origin[0], y),
                     cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return frame


def fps_counter():
    """Generator-based FPS counter. Call next() each frame to get current FPS."""
    import time
    last_time = time.time()
    while True:
        now = time.time()
        fps = 1.0 / (now - last_time) if now != last_time else 0.0
        last_time = now
        yield round(fps, 1)
