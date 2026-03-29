from __future__ import annotations

from collections import Counter, deque
from math import sqrt
from typing import Deque, Dict, List, Tuple

# (track_id, x, y, label) in table or image space — matches BallTracker output
TrackedObject = Tuple[int, int, int, str]


class IDStabilizer:
    """
    Majority vote over recent raw track IDs per spatial slot (nearest-neighbor anchors).
    Smooths brief ID swaps (e.g. 5,5,5,8,5 → stable 5) without changing BallTracker.
    """

    def __init__(
        self,
        history_size: int = 10,
        match_radius: float = 80.0,
        anchor_ema: float = 0.1,
        debug: bool = False,
    ) -> None:
        self.history_size = history_size
        self.match_radius = match_radius
        self.anchor_ema = anchor_ema
        self.debug = bool(debug)
        self.id_history: Dict[int, Deque[int]] = {}
        self._anchor_xy: List[Tuple[float, float]] = []

    @staticmethod
    def _dist(x1: float, y1: float, x2: float, y2: float) -> float:
        return sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)

    def update(self, tracked_objects: List[TrackedObject]) -> List[TrackedObject]:
        if not tracked_objects:
            return []
        n = len(tracked_objects)
        results = list(tracked_objects)
        used_slots: set = set()
        order = sorted(
            range(n), key=lambda i: (tracked_objects[i][1], tracked_objects[i][2])
        )
        for i in order:
            track_id, x, y, label = tracked_objects[i]
            best_j = -1
            best_d = float("inf")
            for j, (ax, ay) in enumerate(self._anchor_xy):
                if j in used_slots:
                    continue
                d = self._dist(float(x), float(y), ax, ay)
                if d < best_d and d <= self.match_radius:
                    best_d = d
                    best_j = j
            if best_j < 0:
                best_j = len(self._anchor_xy)
                self._anchor_xy.append((float(x), float(y)))
                self.id_history[best_j] = deque(maxlen=self.history_size)
            else:
                ax, ay = self._anchor_xy[best_j]
                a = self.anchor_ema
                self._anchor_xy[best_j] = (
                    (1.0 - a) * ax + a * float(x),
                    (1.0 - a) * ay + a * float(y),
                )
            used_slots.add(best_j)
            hist = self.id_history[best_j]
            hist.append(track_id)
            final_id = Counter(hist).most_common(1)[0][0]
            if self.debug and final_id != track_id:
                print(f"[ID_STABLE] raw={track_id}, stable={final_id}")
            results[i] = (final_id, x, y, label)
        return results
