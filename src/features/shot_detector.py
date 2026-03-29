from __future__ import annotations

from typing import List, Optional, Tuple

TrackedObject = Tuple[int, int, int, str]


class ShotDetector:
    """
    Shot timing from ball motion only. Pairs balls across frames by sorted (x, y)
    so pairing does not depend on track IDs.
    """

    def __init__(
        self,
        movement_threshold: float = 2.0,
        min_moving_balls: int = 1,
    ) -> None:
        self.prev_positions: Optional[List[Tuple[int, int]]] = None
        self.state = "idle"
        self.movement_threshold = float(movement_threshold)
        self.min_moving_balls = int(min_moving_balls)

    @staticmethod
    def _positions_sorted(tracked_objects: List[TrackedObject]) -> List[Tuple[int, int]]:
        return sorted(
            ((int(x), int(y)) for (_, x, y, _) in tracked_objects),
            key=lambda p: (p[0], p[1]),
        )

    def update(
        self, tracked_objects: List[TrackedObject]
    ) -> Tuple[str, List[int]]:
        """
        tracked_objects: list of (id, x, y, label) in table or image space.

        Returns (state, moving) where moving is indices into the sorted current
        position list for balls that exceeded movement_threshold vs prior frame.
        """
        current_positions = self._positions_sorted(tracked_objects)

        if self.prev_positions is None:
            self.prev_positions = list(current_positions)
            return "idle", []

        moving: List[int] = []
        n = min(len(current_positions), len(self.prev_positions))
        for i in range(n):
            x1, y1 = self.prev_positions[i]
            x2, y2 = current_positions[i]
            dx = x2 - x1
            dy = y2 - y1
            dist = (dx * dx + dy * dy) ** 0.5
            if dist > self.movement_threshold:
                moving.append(i)

        if len(moving) >= self.min_moving_balls:
            if self.state == "idle":
                self.state = "start"
            else:
                self.state = "moving"
        else:
            if self.state in ("moving", "start"):
                self.state = "end"
            else:
                self.state = "idle"

        self.prev_positions = list(current_positions)

        return self.state, moving
