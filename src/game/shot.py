"""Shot state machine (IDLE / ACTIVE) on camera-compensated ball motion."""
import math
from collections import deque
from statistics import mean, median, pvariance


class ShotStateMachine:
    def __init__(self, fps: float) -> None:
        self.start_scale = 1.6       # start threshold = adaptive noise threshold x this
        self.stop_scale = 0.85       # stop threshold  = adaptive noise threshold x this
        self.still_end_frames = 15   # still frames needed to end a shot
        self.grace_frames = int(round(fps * 5.0))  # pots still count this long after a shot

        self.state = "IDLE"
        self.active = False
        self.still_frames = 0
        self.total_shots = 0
        self.end_frame = -10**9
        self.motion_threshold = 2.5  # adaptive; also used to flag moving balls
        self.rel_motion_by_id: dict[int, float] = {}
        self._frame_median_motions: deque[float] = deque(maxlen=15)
        self._prev_positions: dict = {}

    def reset(self) -> None:
        """Scene cut: back to IDLE and forget the motion history."""
        self._prev_positions.clear()
        self._frame_median_motions.clear()
        self.state = "IDLE"
        self.still_frames = 0
        self.active = False

    def in_window(self, frame_id: int) -> bool:
        """During a shot, or within the grace period after it."""
        return self.active or (frame_id - self.end_frame) <= self.grace_frames

    def _relative_motions(self, objects: list, scale):
        """Per-ball step length; if all balls move alike (camera pan), subtract the mean flow."""
        raw = []
        for tid, x, y, _label in objects:
            if tid in self._prev_positions:
                px, py = self._prev_positions[tid]
                raw.append((tid, float(x) - px, float(y) - py))
        if len(raw) < 2:
            return [(tid, math.hypot(dx, dy)) for tid, dx, dy in raw]
        dxs = [r[1] for r in raw]
        dys = [r[2] for r in raw]
        thr = max((scale.motion_jitter * 2.0) ** 2, (scale.ball_radius_table_px * 0.08) ** 2, 1e-6)
        if pvariance(dxs) + pvariance(dys) < thr:
            mdx, mdy = float(mean(dxs)), float(mean(dys))
            return [(tid, math.hypot(dx - mdx, dy - mdy)) for tid, dx, dy in raw]
        return [(tid, math.hypot(dx, dy)) for tid, dx, dy in raw]

    def update(self, objects: list, scale, frame_id: int):
        """IDLE -> ACTIVE when the fastest ball beats an adaptive noise threshold; back after it settles.

        Returns "start", "end" or None.
        """
        rels = self._relative_motions(objects, scale)
        self.rel_motion_by_id = dict(rels)
        motions = [d for _tid, d in rels]
        max_speed = max(motions) if motions else 0.0

        self._frame_median_motions.append(float(median(motions)) if motions else 0.0)
        noise = float(median(self._frame_median_motions))
        self.motion_threshold = max(noise * 3.0, scale.motion_jitter, 0.4)
        start_thr = max(self.motion_threshold * self.start_scale, scale.motion_jitter * 2.0, 1.2)
        stop_thr = max(self.motion_threshold * self.stop_scale, scale.motion_jitter, 0.8)
        if stop_thr >= start_thr:
            stop_thr = start_thr * 0.55

        event = None
        if self.state == "IDLE":
            if max_speed > start_thr:
                self.state = "ACTIVE"
                self.still_frames = 0
                self.total_shots += 1
                self.end_frame = -10**9
                event = "start"
                print("[SHOT START]")
        else:
            self.still_frames = self.still_frames + 1 if max_speed < stop_thr else 0
            if self.still_frames > self.still_end_frames:
                self.state = "IDLE"
                self.still_frames = 0
                self.end_frame = frame_id
                event = "end"
                print("[SHOT END]")

        self.active = self.state == "ACTIVE"
        self._prev_positions = {tid: (float(x), float(y)) for tid, x, y, _ in objects}
        return event
