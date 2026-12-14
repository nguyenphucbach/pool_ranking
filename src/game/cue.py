"""Cue stick, cue ball path and strike detection.

CueStick works in image px (YOLO boxes); CuePath and StrikeDetector work in table px.
"""
import math
from statistics import median

from game.labels import is_cue_stick, is_cueball


def closest_point_on_box(x1, y1, x2, y2, target):
    """Closest point on an axis-aligned box to `target`."""
    tx, ty = target
    return (min(max(tx, min(x1, x2)), max(x1, x2)), min(max(ty, min(y1, y2)), max(y1, y2)))


class CueStick:
    """Stick-near-ball heuristic plus one stable 'active' stick (the one aiming at the cue ball)."""

    def __init__(self) -> None:
        # Active stick: instant if touching the cue ball, else after a long candidacy
        self.activation_frames = 90
        self.cooldown_frames = 60
        self.extreme_proximity_px = 30.0
        # Stick near the cue ball and moving toward it
        self.ball_proximity_px = 40.0
        self.motion_dot_min = 0.5
        self.speed_min_px = 0.3
        self.reset_proximity()
        self.reset_active()

    def reset_proximity(self) -> None:
        self.near_ball_frames = 0
        self.motion_detected = False
        self.prev_pos: tuple[float, float] | None = None

    def reset_active(self) -> None:
        self.active: tuple[int, float, float, float, float, float] | None = None
        self.candidate: tuple[int, float, float, float, float, float] | None = None
        self.candidate_frames = 0
        self.cooldown_timer = 0

    def update_proximity(self, detections: list) -> None:
        """Image space: stick box near the cue ball and moving toward it."""
        ball = next(((float(d[4]), float(d[5])) for d in detections if is_cueball(str(d[6]))), None)
        if ball is None:
            self.reset_proximity()
            return
        bx, by = ball
        stick, best_d = None, float("inf")
        for x1, y1, x2, y2, _cx, _cy, label, _conf in detections:
            if not is_cue_stick(label):
                continue
            px, py = closest_point_on_box(float(x1), float(y1), float(x2), float(y2), (bx, by))
            d = math.hypot(px - bx, py - by)
            if d < best_d:
                best_d, stick = d, (px, py)
        if stick is None:
            self.reset_proximity()
            return
        sx, sy = stick
        if math.hypot(sx - bx, sy - by) < self.ball_proximity_px:
            self.near_ball_frames += 1
        else:
            self.near_ball_frames = 0
            self.motion_detected = False
        if self.prev_pos is not None:
            vx, vy = sx - self.prev_pos[0], sy - self.prev_pos[1]
            to_x, to_y = bx - sx, by - sy
            to_len = math.hypot(to_x, to_y)
            if to_len > 1e-3:
                to_x, to_y = to_x / to_len, to_y / to_len
            if math.hypot(vx, vy) >= self.speed_min_px and vx * to_x + vy * to_y > self.motion_dot_min:
                self.motion_detected = True
        self.prev_pos = (sx, sy)

    def update_active(self, cue_sticks: list, cue_ball, mapper) -> None:
        """cue_sticks: (x1, y1, x2, y2) image boxes; cue_ball: table-space center or None."""
        if self.cooldown_timer > 0:
            self.cooldown_timer -= 1
        closest = None
        if cue_sticks and cue_ball is not None:
            ix, iy = mapper.inverse_map_point(*cue_ball)
            tix, tiy = float(ix), float(iy)
            best = float("inf")
            for i, (x1, y1, x2, y2) in enumerate(cue_sticks):
                px, py = closest_point_on_box(x1, y1, x2, y2, (tix, tiy))
                d = math.hypot(px - tix, py - tiy)
                if d < best:
                    best, closest = d, (i, x1, y1, x2, y2, d)
        if closest is None:
            self.active, self.candidate, self.candidate_frames = None, None, 0
            return
        if closest[5] < self.extreme_proximity_px:
            self.active = closest
            self.candidate, self.candidate_frames = None, 0
            self.cooldown_timer = self.cooldown_frames
            return
        if self.cooldown_timer > 0:
            return
        if self.candidate is not None and self.candidate[0] == closest[0]:
            self.candidate_frames += 1
        else:
            self.candidate, self.candidate_frames = closest, 1
        if self.candidate_frames >= self.activation_frames:
            self.active = self.candidate
            self.cooldown_timer = self.cooldown_frames
            self.candidate, self.candidate_frames = None, 0


class CuePath:
    """EMA-smoothed cue ball path (yellow line), with a short prediction while the ball is hidden."""

    def __init__(self, mapper, inside_image) -> None:
        self.mapper = mapper
        self.inside_image = inside_image  # (x, y) image px -> bool
        self.max_points = 100
        self.max_jump_table_px = 75.0
        self.smooth_alpha = 0.7
        self.still_threshold = 6
        self.occlusion_max_predict_frames = 5
        self.occlusion_velocity_decay = 0.85
        self.reset()

    def reset(self) -> None:
        self.trajectory: list[tuple[float, float]] = []
        self.smooth_pos: tuple[float, float] | None = None
        self.still_frames = 0
        self.velocity = (0.0, 0.0)
        self.is_moving = False
        self.prev_pos: tuple[float, float] | None = None
        self.missing_frames = 0
        self._last_frame_predicted = False
        self._had_predicted_prev_frame = False

    def prepare(self, cue_ball, scale):
        """Cue ball position this frame; while briefly hidden, predict from decaying velocity."""
        had_predicted_prev = self._last_frame_predicted
        self._had_predicted_prev_frame = had_predicted_prev
        cue_pos = cue_ball
        if cue_ball is not None:
            self.missing_frames = 0
        else:
            self.missing_frames += 1
            if self.prev_pos is not None and self.missing_frames <= self.occlusion_max_predict_frames:
                px, py = self.prev_pos
                vx = self.velocity[0] * self.occlusion_velocity_decay
                vy = self.velocity[1] * self.occlusion_velocity_decay
                self.velocity = (vx, vy)
                if abs(vx) < 20.0 and abs(vy) < 20.0:
                    cue_pos = (px + vx, py + vy)
        if cue_ball is not None and self.prev_pos is not None:
            px, py = self.prev_pos
            jump = math.hypot(cue_ball[0] - px, cue_ball[1] - py)
            if jump > scale.prediction_error_threshold and had_predicted_prev:
                self.velocity = (0.0, 0.0)
            else:
                self.velocity = (cue_ball[0] - px, cue_ball[1] - py)
        detected = cue_ball is not None
        self._last_frame_predicted = cue_pos is not None and not detected
        return cue_pos, detected

    def _point_ok(self, tx: float, ty: float, last) -> bool:
        """Point must project inside the table quad and not jump far from the last path point."""
        if not self.inside_image(*self.mapper.inverse_map_point(tx, ty)):
            return False
        return last is None or math.hypot(tx - last[0], ty - last[1]) <= self.max_jump_table_px

    def update(self, cue_pos, detected: bool, scale) -> None:
        """Only real detections add points; predictions just carry the smoothed position."""
        if cue_pos is None:
            return
        prev = self.prev_pos
        if prev is not None:
            step = math.hypot(cue_pos[0] - prev[0], cue_pos[1] - prev[1])
            if detected and self._had_predicted_prev_frame and self.trajectory and step > scale.prediction_error_threshold:
                self.smooth_pos = self.trajectory[-1]  # prediction was wrong: snap back
            if step > 1.0:
                self.is_moving = True
                self.still_frames = 0
            else:
                self.still_frames += 1
        else:
            self.is_moving = True
        if self.still_frames >= self.still_threshold:
            self.is_moving = False

        if self.is_moving:
            last = self.trajectory[-1] if self.trajectory else None
            if self.smooth_pos is None:
                candidate = cue_pos
            else:
                a = self.smooth_alpha
                candidate = (a * cue_pos[0] + (1.0 - a) * self.smooth_pos[0],
                             a * cue_pos[1] + (1.0 - a) * self.smooth_pos[1])
            if self._point_ok(candidate[0], candidate[1], last):
                self.smooth_pos = candidate
            elif last is not None:
                self.smooth_pos = last

            sp = self.smooth_pos
            if detected and sp is not None:
                too_close = last is not None and math.hypot(sp[0] - last[0], sp[1] - last[1]) < scale.cue_trajectory_noise_skip_px
                if not too_close and self._point_ok(sp[0], sp[1], last):
                    self.trajectory.append(sp)
                    self.trajectory = self.trajectory[-self.max_points:]
        self.prev_pos = cue_pos


class StrikeDetector:
    """Cue strike by speed spike, soft push (stick close + small motion) or sustained stick contact."""

    def __init__(self) -> None:
        self.display_frames = 20
        self.speed_history_max = 32
        self.rest_speed_max = 1.5
        self.min_speed_px = 4.0
        self.soft_shot_speed_min = 1.0
        self.close_threshold_frames = 2
        self.close_distance_px = 45.0
        self.ball_motion_window = 5
        self.contact_threshold = 2
        self.reset()

    def reset(self) -> None:
        """Called at shot start."""
        self.detected = False
        self.frame: int | None = None
        self.speed_history: list[float] = []
        self.soft_detected = False
        self.close_frames = 0
        self.ball_prev_pos: tuple[float, float] | None = None
        self.ball_motion_accum = 0.0
        self.contact_frames = 0

    def visible(self, frame_id: int) -> bool:
        """Show the CUE STRIKE banner for a short while after a strike."""
        return self.frame is not None and self.detected and frame_id - self.frame < self.display_frames

    def _mark(self, frame_id: int, message: str) -> None:
        self.detected = True
        self.frame = frame_id
        print(message)

    def update_spike(self, cue_pos, detected: bool, prev_pos, stick: CueStick, scale, frame_id: int) -> bool:
        """Strike = cue ball speed jumps from near-rest (or well above its recent median).

        prev_pos is the cue path's position from the previous frame. Returns True on a teleport
        (mapping glitch / new view): the caller should drop the target and the stick state.
        """
        if cue_pos is None:
            return False
        speed = 0.0
        if prev_pos is not None:
            speed = math.hypot(cue_pos[0] - prev_pos[0], cue_pos[1] - prev_pos[1])
            if speed > scale.cue_mapping_jump_reset_px and detected:
                self.speed_history = []
                return True
        self.speed_history.append(speed)
        self.speed_history = self.speed_history[-self.speed_history_max:]
        if self.detected:
            return False

        hist = self.speed_history
        current = hist[-1]
        prev = hist[-2] if len(hist) >= 2 else 0.0
        prev2 = hist[-3] if len(hist) >= 3 else 0.0
        n = min(16, len(hist) - 1)
        baseline = float(median(hist[:-1][-n:])) if n else 0.0
        small_thr = max(scale.motion_jitter, self.soft_shot_speed_min * 0.5, 0.5)

        adaptive_spike = len(hist) >= 4 and current > baseline * 2.0 and current > small_thr
        rest_spike = current > 2.0 and (
            (prev < self.rest_speed_max and current > self.min_speed_px)
            or (current > (prev + prev2) / 2.0 * 1.8 and current - prev > 1.5)
        )
        if adaptive_spike or rest_spike:
            self._mark(frame_id, f"[STRIKE] Cue strike at frame {frame_id}")
        elif stick.near_ball_frames > 2 and stick.motion_detected and self.soft_shot_speed_min < current < 2.0:
            self._mark(frame_id, f"[STRIKE] Cue strike (soft proximity) at frame {frame_id}")
        return False

    def update_soft(self, cue_ball, active_cue, mapper, scale, frame_id: int) -> None:
        """Active stick center close to the cue ball for a few frames + small accumulated ball motion."""
        close = False
        if active_cue is not None and cue_ball is not None:
            _i, x1, y1, x2, y2, _d = active_cue
            ix, iy = mapper.inverse_map_point(*cue_ball)
            close = math.hypot((x1 + x2) * 0.5 - float(ix), (y1 + y2) * 0.5 - float(iy)) < self.close_distance_px
        self.close_frames = self.close_frames + 1 if close else 0

        if cue_ball is not None and self.ball_prev_pos is not None:
            self.ball_motion_accum += math.hypot(cue_ball[0] - self.ball_prev_pos[0],
                                                 cue_ball[1] - self.ball_prev_pos[1])
        if frame_id % self.ball_motion_window == 0:
            self.ball_motion_accum *= 0.5
        moved = self.ball_motion_accum > max(2.0, scale.motion_jitter * 2.0)

        if (not self.detected and not self.soft_detected
                and self.close_frames >= self.close_threshold_frames and moved):
            self.soft_detected = True
            self.ball_motion_accum = 0.0
            self._mark(frame_id, f"[SOFT STRIKE] Cue strike at frame {frame_id}")
        if cue_ball is not None:
            self.ball_prev_pos = cue_ball

    def update_contact(self, cue_ball, active_cue, mapper, scale, frame_id: int) -> None:
        """Active stick box touching the cue ball for a few frames (fast stop shots)."""
        contact = False
        if active_cue is not None and cue_ball is not None:
            _i, x1, y1, x2, y2, _d = active_cue
            ix, iy = mapper.inverse_map_point(*cue_ball)
            tix, tiy = float(ix), float(iy)
            px, py = closest_point_on_box(x1, y1, x2, y2, (tix, tiy))
            contact = math.hypot(px - tix, py - tiy) < scale.cue_contact_distance_px
        self.contact_frames = self.contact_frames + 1 if contact else 0
        if not self.detected and self.contact_frames >= self.contact_threshold:
            self.contact_frames = 0
            self._mark(frame_id, f"[CONTACT STRIKE] at frame {frame_id}")
