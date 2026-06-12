"""
ppe_checker.py
Checks PPE / ID-card compliance by associating "person" detections
with nearby "helmet" / "no_helmet" / "id_card" detections.
"""

import math


def _centroid(box):
    x1, y1, x2, y2 = box
    return ((x1 + x2) // 2, (y1 + y2) // 2)


def _distance(c1, c2):
    return math.hypot(c1[0] - c2[0], c1[1] - c2[1])


class PPEChecker:
    def __init__(self, proximity_threshold: int = 100):
        """
        Args:
            proximity_threshold: Max pixel distance to associate a PPE item with a person
        """
        self.proximity_threshold = proximity_threshold

    def check(self, detections: list):
        """
        Returns a list of compliance results, one per detected person:
        [{"person_box": (...), "helmet": bool, "id_card": bool, "compliant": bool}, ...]
        """
        people = [d for d in detections if d["cls"] == "person"]
        helmets = [d for d in detections if d["cls"] == "helmet"]
        no_helmets = [d for d in detections if d["cls"] == "no_helmet"]
        id_cards = [d for d in detections if d["cls"] == "id_card"]

        results = []
        for person in people:
            p_center = _centroid(person["box"])

            has_helmet = any(
                _distance(p_center, _centroid(h["box"])) < self.proximity_threshold
                for h in helmets
            )
            flagged_no_helmet = any(
                _distance(p_center, _centroid(h["box"])) < self.proximity_threshold
                for h in no_helmets
            )
            has_id = any(
                _distance(p_center, _centroid(i["box"])) < self.proximity_threshold
                for i in id_cards
            )

            helmet_ok = has_helmet and not flagged_no_helmet
            compliant = helmet_ok and has_id

            results.append({
                "person_box": person["box"],
                "helmet": helmet_ok,
                "id_card": has_id,
                "compliant": compliant
            })

        return results

    @staticmethod
    def summary(results: list) -> dict:
        """Aggregate compliance stats for dashboard display."""
        total = len(results)
        compliant = sum(1 for r in results if r["compliant"])
        return {
            "total_people": total,
            "compliant": compliant,
            "non_compliant": total - compliant,
            "compliance_rate": round((compliant / total) * 100, 1) if total else 100.0
        }
