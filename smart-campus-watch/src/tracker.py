"""
tracker.py
Lightweight centroid-based tracker used to determine how long an
object (e.g., a bag) has remained stationary in the frame —
the core logic behind the "Unattended Object Alert" feature.
"""

import time
import math


class CentroidTracker:
    def __init__(self, max_distance: int = 50, stationary_time_threshold: float = 15.0):
        """
        Args:
            max_distance: Max pixel distance to consider the same object across frames
            stationary_time_threshold: Seconds an object must stay still to trigger an alert
        """
        self.objects = {}  # id -> {"centroid": (x,y), "first_seen": ts, "last_moved": ts}
        self.next_id = 0
        self.max_distance = max_distance
        self.stationary_time_threshold = stationary_time_threshold

    @staticmethod
    def _centroid(box):
        x1, y1, x2, y2 = box
        return ((x1 + x2) // 2, (y1 + y2) // 2)

    def update(self, detections: list, target_cls: str = "bag"):
        """
        Update tracker with current frame's detections (filtered by target_cls).

        Returns:
            List of (object_id, centroid, stationary_seconds, is_alert) tuples
        """
        now = time.time()
        current_centroids = [self._centroid(d["box"]) for d in detections if d["cls"] == target_cls]
        results = []
        matched_ids = set()

        for c in current_centroids:
            best_id, best_dist = None, float("inf")
            for obj_id, data in self.objects.items():
                if obj_id in matched_ids:
                    continue
                dist = math.hypot(c[0] - data["centroid"][0], c[1] - data["centroid"][1])
                if dist < best_dist:
                    best_dist, best_id = dist, obj_id

            if best_id is not None and best_dist <= self.max_distance:
                # Same object — check if it moved significantly
                if best_dist > 5:  # small movement tolerance
                    self.objects[best_id]["last_moved"] = now
                self.objects[best_id]["centroid"] = c
                matched_ids.add(best_id)
                obj_id = best_id
            else:
                # New object
                obj_id = self.next_id
                self.next_id += 1
                self.objects[obj_id] = {"centroid": c, "first_seen": now, "last_moved": now}
                matched_ids.add(obj_id)

            stationary_secs = now - self.objects[obj_id]["last_moved"]
            is_alert = stationary_secs >= self.stationary_time_threshold
            results.append((obj_id, c, stationary_secs, is_alert))

        # Remove objects not seen this frame
        stale = [oid for oid in self.objects if oid not in matched_ids]
        for oid in stale:
            del self.objects[oid]

        return results
