"""Per-ball motion in table px per processed frame."""
from math import sqrt


class BallMotion:
    def __init__(self) -> None:
        self.prev_positions: dict = {}
        self.prev_velocities: dict = {}
        self.last_frame_move: dict[int, float] = {}  # this frame's step per id
        self.last_seen_moving: dict[int, bool] = {}

    def clear_frame(self) -> None:
        self.last_frame_move.clear()

    def update(self, objects: list, current_ids: set, rel_motion_by_id: dict, threshold: float) -> set:
        """Record each ball's step (camera-compensated when available) and velocity.

        Returns the ids moving faster than `threshold`; a ball seen for the first time counts as moving.
        """
        moving: set = set()
        for tid, x, y, _label in objects:
            prev = self.prev_positions.get(tid)
            vx, vy = 0.0, 0.0
            if prev is not None:
                dist = rel_motion_by_id.get(tid)
                if dist is None:
                    dx, dy = x - prev[0], y - prev[1]
                    dist = sqrt(dx * dx + dy * dy)
                vx, vy = float(x - prev[0]), float(y - prev[1])
                if dist > threshold:
                    moving.add(tid)
                self.last_frame_move[tid] = dist
            else:
                moving.add(tid)
                self.last_frame_move[tid] = 0.0
            self.prev_positions[tid] = (x, y)
            self.prev_velocities[tid] = (vx, vy)
        for tid in current_ids:
            self.last_seen_moving[tid] = tid in moving
        return moving

    def forget(self, tid: int) -> None:
        for d in (self.prev_positions, self.prev_velocities, self.last_seen_moving):
            d.pop(tid, None)
