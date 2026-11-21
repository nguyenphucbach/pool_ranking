"""New rack: many still object balls packed together for a while."""
import math

from game.labels import is_cueball


class RackDetector:
    def __init__(self) -> None:
        self.confirm_frames = 15
        self.spread_multiplier = 12.0  # max cluster size, in ball radii
        self.min_ball_count = 6  # YOLO separates only ~7 balls of a tight 9-ball rack; all object balls must be in the cluster
        self.reset()

    def reset(self) -> None:
        self._cluster_frames = 0
        self._active = False

    def update(self, objects: list, last_frame_move: dict, scale, frame_id: int) -> bool:
        """True once per rack, on the frame it is confirmed."""
        balls = [(tid, x, y) for tid, x, y, lab in objects if not is_cueball(lab)]
        if len(balls) < self.min_ball_count:
            self.reset()
            return False
        xs = [b[1] for b in balls]
        ys = [b[2] for b in balls]
        spread = math.hypot(max(xs) - min(xs), max(ys) - min(ys))
        still = all(last_frame_move.get(tid, 0.0) < scale.pocket_still_speed_px * 2.0 for tid, _, _ in balls)
        if spread > scale.ball_radius_table_px * self.spread_multiplier or not still:
            self.reset()
            return False
        self._cluster_frames += 1
        if self._cluster_frames >= self.confirm_frames and not self._active:
            self._active = True
            print(f"[NEW RACK] detected at frame {frame_id}")
            return True
        return False
