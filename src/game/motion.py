"""Per-ball motion in table px per processed frame."""
from math import sqrt


class BallMotion:
    def __init__(self) -> None:
        self.prev_positions: dict = {}
        self.prev_velocities: dict = {}
        self.last_frame_move: dict[int, float] = {}  # this frame's step per id
        self.last_seen_moving: dict[int, bool] = {}
        self.max_gap_frames = 3  # an older previous position is stale: the ball counts as newly seen
        self._frame = 0
        self._seen_frame: dict[int, int] = {}

    def clear_frame(self) -> None:
        self.last_frame_move.clear()

    def update(self, objects: list, current_ids: set, rel_motion_by_id: dict, threshold: float) -> set:
        """Record each ball's step (camera-compensated when available) and velocity.

        Returns the ids moving faster than `threshold`; a ball seen for the first time counts as moving.
        """
        moving: set = set()
        self._frame += 1
        for tid, x, y, _label in objects:
            prev = self.prev_positions.get(tid)
            gap = max(1, self._frame - self._seen_frame.get(tid, -10**9))  # 0 only for a duplicate id this frame
            if gap > self.max_gap_frames:
                prev = None
            self._seen_frame[tid] = self._frame
            vx, vy = 0.0, 0.0
            if prev is not None:
                dist = rel_motion_by_id.get(tid)
                if dist is None:
                    dx, dy = x - prev[0], y - prev[1]
                    dist = sqrt(dx * dx + dy * dy) / gap
                vx, vy = float(x - prev[0]) / gap, float(y - prev[1]) / gap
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
        for d in (self.prev_positions, self.prev_velocities, self.last_seen_moving, self._seen_frame):
            d.pop(tid, None)
