"""Target ball: the object ball nearest the cue ball right after a strike, and its path."""
import math

from game.labels import is_cueball


class TargetTracker:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.ball_id = None
        self.locked = False
        self.active = False
        self.trajectory: list[tuple[float, float]] = []

    @property
    def path(self):
        """Path to draw, or None when there is no target."""
        return self.trajectory if self.ball_id is not None else None

    def update(self, objects: list, *, shot_active: bool, strike_detected: bool, contact_distance: float) -> None:
        """objects: stabilized (id, x, y, label) in table space."""
        if not shot_active:
            return
        if self.ball_id is not None and any(tid == self.ball_id and is_cueball(lab) for tid, _, _, lab in objects):
            self.reset()

        if strike_detected and not self.locked:
            cue = next(((tid, float(x), float(y)) for tid, x, y, lab in objects if is_cueball(lab)), None)
            if cue is not None:
                cue_id, cx, cy = cue
                best_id, best_d = None, float("inf")
                for tid, x, y, lab in objects:
                    if tid == cue_id or is_cueball(lab):
                        continue
                    d = math.hypot(cx - float(x), cy - float(y))
                    if d < best_d:
                        best_id, best_d = tid, d
                if best_id is not None and best_d < contact_distance:
                    # Stabilized IDs can repeat; the first object with that ID is used.
                    start = next((float(x), float(y)) for tid, x, y, _ in objects if tid == best_id)
                    self.ball_id = best_id
                    self.locked = True
                    self.trajectory = [start]
                    self.active = True
                    print(f"[TARGET] Ball {best_id} selected")

        if self.active and self.ball_id is not None:
            for tid, x, y, lab in objects:
                if tid == self.ball_id:
                    if is_cueball(lab):
                        self.reset()
                    else:
                        self.trajectory.append((float(x), float(y)))
                    break
