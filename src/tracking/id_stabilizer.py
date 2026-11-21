from __future__ import annotations

from collections import Counter, deque
from math import sqrt
from typing import Deque, Dict, List, Tuple

from tracking.ball_tracker import TrackedObject


class IDStabilizer:
    """
    Smooths brief ID swaps from BallTracker (e.g. 5,5,5,8,5 -> 5).

    Each object is matched to the nearest spatial "slot" (a slowly moving anchor);
    the emitted ID is the majority of the last `history_size` raw IDs seen in that slot.
    """

    def __init__(self, history_size: int = 10, match_radius: float = 80.0, anchor_ema: float = 0.1) -> None:
        self.history_size = history_size
        self.match_radius = match_radius
        self.anchor_ema = anchor_ema
        self._anchors: List[Tuple[float, float]] = []
        self._id_history: Dict[int, Deque[int]] = {}

    def update(self, tracked_objects: List[TrackedObject]) -> List[TrackedObject]:
        results = list(tracked_objects)
        used_slots: set = set()
        order = sorted(range(len(tracked_objects)), key=lambda i: (tracked_objects[i][1], tracked_objects[i][2]))
        for i in order:
            track_id, x, y, label = tracked_objects[i]
            fx, fy = float(x), float(y)
            best_j, best_d = -1, float("inf")
            for j, (ax, ay) in enumerate(self._anchors):
                if j in used_slots:
                    continue
                d = sqrt((fx - ax) ** 2 + (fy - ay) ** 2)
                if d < best_d and d <= self.match_radius:
                    best_j, best_d = j, d
            if best_j < 0:
                best_j = len(self._anchors)
                self._anchors.append((fx, fy))
                self._id_history[best_j] = deque(maxlen=self.history_size)
            else:
                ax, ay = self._anchors[best_j]
                a = self.anchor_ema
                self._anchors[best_j] = ((1.0 - a) * ax + a * fx, (1.0 - a) * ay + a * fy)
            used_slots.add(best_j)
            hist = self._id_history[best_j]
            hist.append(track_id)
            results[i] = (Counter(hist).most_common(1)[0][0], x, y, label)
        return results
