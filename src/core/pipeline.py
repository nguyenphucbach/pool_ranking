"""
Per-frame processing: YOLO -> table mapping -> tracking -> shot / strike / pocket logic -> overlay.

All game logic runs in table space (1000x500, see TableMapper); only drawing goes back to image pixels.
"""
import csv
import math
import os
from collections import deque
from math import sqrt
from statistics import mean, median, pvariance

import cv2
import numpy as np

from detection.yolo_detector import YOLODetector
from preprocessing.table_mapper import TableMapper
from tracking.ball_tracker import BallTracker
from tracking.id_stabilizer import IDStabilizer

CUEBALL_LABELS = {"cueball", "cue_ball", "white", "whiteball", "white_ball"}

WHITE = (255, 255, 255)
GREEN = (0, 255, 0)
YELLOW = (0, 255, 255)
RED = (0, 0, 255)
GRAY = (100, 100, 100)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def _norm_label(label: str) -> str:
    return label.lower().replace(" ", "").replace("-", "_")


def is_cueball(label: str) -> bool:
    """White cue ball (not the 'cue' stick class)."""
    return _norm_label(label) in CUEBALL_LABELS


def is_cue_stick(label: str) -> bool:
    return _norm_label(label) == "cue"


def closest_point_on_box(x1, y1, x2, y2, target):
    """Closest point on an axis-aligned box to `target`."""
    tx, ty = target
    return (min(max(tx, min(x1, x2)), max(x1, x2)), min(max(ty, min(y1, y2)), max(y1, y2)))


POCKETS = [
    (0.0, 0.0),
    (TableMapper.DST_W / 2, 0.0),
    (float(TableMapper.DST_W), 0.0),
    (float(TableMapper.DST_W), float(TableMapper.DST_H)),
    (TableMapper.DST_W / 2, float(TableMapper.DST_H)),
    (0.0, float(TableMapper.DST_H)),
]


def nearest_pocket(tx: float, ty: float):
    """(distance, (px, py)) to the closest of the six pockets, in table px."""
    return min(((sqrt((tx - px) ** 2 + (ty - py) ** 2), (px, py)) for px, py in POCKETS), key=lambda t: t[0])


class Pipeline:
    def __init__(self, fps: float = 30.0, model_path=None, log_path: str = os.path.join("outputs", "logs", "detections.csv")):
        self.fps = float(fps) if fps and fps > 1e-6 else 30.0
        self.mapper = TableMapper()
        self.detector = YOLODetector(model_path) if model_path else YOLODetector()
        self.tracker = BallTracker()
        self.id_stabilizer = IDStabilizer()
        self.frame_id = 0

        # CSV log: every 5th processed frame, stabilized (id, x, y, label) in table space.
        os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
        self._csv_file = open(log_path, "a", newline="", encoding="utf-8")
        self._csv_writer = csv.writer(self._csv_file)
        if self._csv_file.tell() == 0:
            self._csv_writer.writerow(["frame_id", "ball_id", "x", "y", "label"])

        # Display options
        self.show_warped_debug = False
        self.draw_cue_stick_debug = True

        # Table setup (4 clicks)
        self.click_points: list[tuple[int, int]] = []
        self.table_initialized = False
        self.table_polygon_np: np.ndarray | None = None

        # Detection filter
        self.table_margin = 20
        self.detection_box_min = 8
        self.detection_box_max = 60
        self.detection_min_confidence = 0.5

        # Scene cut
        self._prev_gray = None
        self.scene_change_threshold = 30.0

        # Zoom-dependent scale, recomputed each frame from mean ball size (table px)
        self.ball_radius_table_px = 12.0
        self.contact_distance = 25.0
        self.motion_jitter = 1.8
        self.pocket_radius = 54.0
        self.pocket_outer_radius_px = 52.0
        self.pocket_inner_radius_px = 30.0
        self.pocket_still_speed_px = 2.0
        self.prediction_error_threshold = 25.0
        self.cue_trajectory_noise_skip_px = 2.0
        self.cue_mapping_jump_reset_px = 150.0
        self.cue_contact_distance_px = 20.0

        # Shot state machine (IDLE / ACTIVE) on camera-compensated ball motion
        self.shot_state = "IDLE"
        self.shot_active = False
        self.still_frames = 0
        self.total_shots = 0
        self.shot_speed_start_scale = 1.6
        self.shot_speed_stop_scale = 0.85
        self.shot_still_end_frames = 15
        self.shot_grace_frames = int(round(self.fps * 5.0))  # pots still count this long after a shot
        self._shot_end_frame = -10**9
        self.motion_threshold_adaptive = 2.5
        self._frame_median_motions: deque[float] = deque(maxlen=15)
        self.prev_positions_motion: dict = {}
        self._last_rel_motion_by_id: dict[int, float] = {}

        # Per-track motion (table px per processed frame)
        self.prev_positions: dict = {}
        self.prev_velocities: dict = {}
        self._last_frame_move: dict[int, float] = {}

        # Occlusion: a ball that vanishes near a pocket while moving counts as potted
        self.missing_frames: dict[int, int] = {}
        self.last_positions: dict[int, tuple[float, float]] = {}
        self.last_seen_moving: dict[int, bool] = {}
        self.was_active_when_lost: dict[int, bool] = {}
        self.track_labels: dict[int, str] = {}
        self.pot_occlusion_min_frames = 31
        self.pot_far_prune_frames = 200
        self.pot_direction_min_alignment = 0.35  # cosine(velocity, direction to pocket)

        # Pocket zones (visible ball sinking into a pocket)
        self.pocket_candidates: dict = {}
        self.pocketed_balls: set = set()
        self.recently_potted: dict[int, dict] = {}  # for undo if the ball reappears
        self.pot_undo_window_frames = int(round(self.fps * 3.0))
        self.pot_undo_radius_px = self.ball_radius_table_px * 2.0
        self.pocket_candidate_min_frames = 5
        self.pocket_confirm_wait_frames = 10
        self.pocket_total_in_zone_frames = 15
        self.pocket_min_inner_frames = 5

        # HUD ball count (debounced) and new-rack detection
        self._balls_display: int | None = None
        self._balls_candidate: int | None = None
        self._balls_candidate_frames = 0
        self.balls_on_table_stable_frames = 10
        self.rack_cluster_confirm_frames = 15
        self.rack_cluster_spread_multiplier = 12.0
        self.rack_min_ball_count = 10
        self._rack_cluster_frames = 0
        self._rack_active = False

        # Active cue stick (YOLO class "cue") closest to the cue ball
        self.active_cue: tuple[int, float, float, float, float, float] | None = None
        self.cue_candidate: tuple[int, float, float, float, float, float] | None = None
        self.cue_candidate_frames = 0
        self.cue_activation_frames = 90
        self.cue_cooldown_frames = 60
        self.cue_cooldown_timer = 0
        self.cue_extreme_proximity_px = 30.0

        # Stick-near-ball heuristic (image px)
        self.cue_near_ball_frames = 0
        self.cue_motion_detected = False
        self.cue_stick_prev_pos: tuple[float, float] | None = None
        self.cue_stick_ball_proximity_px = 40.0
        self.cue_stick_motion_dot_min = 0.5
        self.cue_stick_speed_min_px = 0.3
        self.cue_soft_shot_speed_min = 1.0

        # Strike detection: speed spike, soft push, sustained contact
        self.cue_strike_detected = False
        self.cue_strike_frame: int | None = None
        self.cue_strike_duration = 20
        self.cue_speed_history: list[float] = []
        self.cue_speed_history_max = 32
        self.cue_rest_speed_max = 1.5
        self.cue_min_speed_px = 4.0
        self.soft_strike_detected = False
        self.cue_close_frames = 0
        self.cue_close_threshold_frames = 2
        self.cue_close_distance_px = 45.0
        self.cue_ball_prev_pos: tuple[float, float] | None = None
        self.cue_ball_motion_accum = 0.0
        self.cue_ball_motion_window = 5
        self.cue_contact_frames = 0
        self.cue_contact_threshold = 2

        # Cue ball path (yellow line): smoothed, with short occlusion prediction
        self.cue_trajectory: list[tuple[float, float]] = []
        self.cue_trajectory_max_points = 100
        self.cue_trajectory_max_jump_table_px = 75.0
        self.cue_smooth_alpha = 0.7
        self.cue_still_threshold = 6
        self.cue_occlusion_max_predict_frames = 5
        self.cue_occlusion_velocity_decay = 0.85
        self._reset_cue_path()

        # Target ball (red line): closest object ball to the cue ball at strike time
        self._reset_target()

    # ------------------------------------------------------------------ resets

    def _reset_cue_path(self) -> None:
        self.cue_trajectory = []
        self.cue_smooth_pos: tuple[float, float] | None = None
        self.cue_still_frames = 0
        self.cue_velocity = (0.0, 0.0)
        self.cue_is_moving = False
        self.cue_prev_pos: tuple[float, float] | None = None
        self.cue_missing_frames = 0
        self._cue_last_frame_predicted = False
        self._cue_had_predicted_prev_frame = False

    def _reset_target(self) -> None:
        self.target_ball_id = None
        self.target_locked = False
        self.target_active = False
        self.target_trajectory: list[tuple[float, float]] = []

    def _reset_stick_proximity(self) -> None:
        self.cue_near_ball_frames = 0
        self.cue_motion_detected = False
        self.cue_stick_prev_pos = None

    def _reset_active_cue(self) -> None:
        self.active_cue = None
        self.cue_candidate = None
        self.cue_candidate_frames = 0
        self.cue_cooldown_timer = 0

    def _reset_occlusion_state(self) -> None:
        self.missing_frames.clear()
        self.last_positions.clear()
        self.last_seen_moving.clear()
        self.was_active_when_lost.clear()
        self.track_labels.clear()
        self._balls_display = None
        self._balls_candidate = None
        self._balls_candidate_frames = 0

    def _on_scene_cut(self) -> None:
        self.tracker.freeze_frames = 15
        self._reset_cue_path()
        self._reset_target()
        self._reset_stick_proximity()
        self._reset_active_cue()
        self.prev_positions_motion.clear()
        self._frame_median_motions.clear()
        self._reset_occlusion_state()
        self._rack_cluster_frames = 0
        self._rack_active = False
        self.shot_state = "IDLE"
        self.still_frames = 0
        self.shot_active = False

    def _on_shot_start(self) -> None:
        self.total_shots += 1
        self._reset_cue_path()
        self.cue_speed_history = []
        self.cue_strike_detected = False
        self.cue_strike_frame = None
        self.soft_strike_detected = False
        self.cue_close_frames = 0
        self.cue_ball_prev_pos = None
        self.cue_ball_motion_accum = 0.0
        self.cue_contact_frames = 0
        self._reset_target()
        self._reset_stick_proximity()
        self._reset_active_cue()
        self._shot_end_frame = -10**9
        print("[SHOT START]")

    # ------------------------------------------------------------- table setup

    def mouse_callback(self, event: int, x: int, y: int, flags=None, param=None) -> None:
        """OpenCV mouse callback: collect 4 table corners, then lock the homography."""
        if event != cv2.EVENT_LBUTTONDOWN or self.table_initialized or len(self.click_points) >= 4:
            return
        self.click_points.append((int(x), int(y)))
        print(f"[CLICK] Point {len(self.click_points)}: {(int(x), int(y))}")
        if len(self.click_points) < 4:
            return
        pts = self.mapper.order_points(np.array(self.click_points, dtype=np.float32))
        self.mapper.set_manual_corners(pts)
        self.table_polygon_np = pts.astype(np.int32)
        self.table_initialized = True
        print("✅ Table initialized and locked")

    def _draw_setup_prompt(self, frame):
        out = frame.copy()
        cv2.putText(out, f"CLICK 4 TABLE CORNERS ({len(self.click_points)}/4)  - press q to quit",
                    (20, 40), FONT, 0.8, YELLOW, 2, cv2.LINE_AA)
        for i, (px, py) in enumerate(self.click_points):
            cv2.circle(out, (px, py), 6, YELLOW, -1)
            cv2.putText(out, str(i + 1), (px + 8, py - 8), FONT, 0.7, YELLOW, 2, cv2.LINE_AA)
        if len(self.click_points) >= 2:
            pts = np.array(self.click_points, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(out, [pts], False, YELLOW, 2)
        return out

    def _inside_table_image(self, x: float, y: float) -> bool:
        try:
            return cv2.pointPolygonTest(self.table_polygon_np, (float(x), float(y)), False) >= 0
        except cv2.error:
            return True

    # -------------------------------------------------------------- main step

    def process_frame(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self._prev_gray is not None and float(cv2.mean(cv2.absdiff(gray, self._prev_gray))[0]) > self.scene_change_threshold:
            self._on_scene_cut()
        self._prev_gray = gray
        self.frame_id += 1

        if not self.table_initialized:
            return self._draw_setup_prompt(frame)

        detections = self.detector.detect(frame)
        self._update_stick_proximity(detections)
        output = frame.copy()

        balls, positions, cue_sticks = self._split_detections(detections)
        self._update_dynamic_scale(balls)

        tracked = self.tracker.update(frame, balls, self.frame_id, positions)
        objects = self.id_stabilizer.update(tracked)
        current_ids = {tid for tid, _, _, _ in objects}
        cue_ball = next(((float(x), float(y)) for _, x, y, lab in objects if is_cueball(lab)), None)

        self._update_active_cue(cue_sticks, cue_ball)
        if self.draw_cue_stick_debug and self.active_cue is not None:
            _i, ax1, ay1, ax2, ay2, _d = self.active_cue
            cv2.rectangle(output, (int(ax1), int(ay1)), (int(ax2), int(ay2)), GREEN, 3)

        self._update_occlusion_counters(objects, current_ids)
        self._check_pot_undo(objects)
        self._last_frame_move.clear()
        self._update_shot_state(objects)
        moving_ids = self._update_ball_motion(objects, current_ids)

        for tid in list(self.missing_frames.keys()):
            if tid in current_ids:
                continue
            self._prune_stale_occlusion_if_far(tid)
            if tid in self.missing_frames and self._eligible_potted_by_occlusion(tid):
                self._confirm_pocket(tid)
        self._update_pocket_detection(objects, current_ids)
        self._update_rack_detection(objects)

        cue_pos, cue_detected = self._prepare_cue_position(cue_ball)
        self._update_cue_strike_spike(cue_pos, cue_detected)
        self._update_cue_trajectory(cue_pos, cue_detected)
        self._draw_path(output, self.cue_trajectory, YELLOW, 2)
        self._update_soft_strike(cue_ball)
        self._update_contact_strike(cue_ball)
        self._update_target_ball(objects)

        if self.frame_id % 5 == 0 and objects:
            self._csv_writer.writerows([[self.frame_id, tid, x, y, lab] for tid, x, y, lab in objects])

        self._draw_overlay(output, frame, balls, objects, moving_ids)
        return output

    def close(self) -> None:
        if self._csv_file and not self._csv_file.closed:
            self._csv_file.close()

    def __del__(self):
        if getattr(self, "_csv_file", None) is not None:
            self.close()

    # ------------------------------------------------------------- detection

    def _split_detections(self, detections: list):
        """Keep confident, ball-sized boxes whose center maps inside the table; collect cue-stick boxes."""
        balls, positions, cue_sticks = [], [], []
        margin = self.table_margin
        for det in detections:
            x1, y1, x2, y2, cx, cy, label, conf = det
            if is_cue_stick(label):
                cue_sticks.append((float(x1), float(y1), float(x2), float(y2)))
                continue
            if conf < self.detection_min_confidence:
                continue
            w, h = x2 - x1, y2 - y1
            if not (self.detection_box_min <= w <= self.detection_box_max and self.detection_box_min <= h <= self.detection_box_max):
                continue
            mx, my = self.mapper.map_point(float(cx), float(cy))
            if not (margin <= mx <= self.mapper.DST_W - margin and margin <= my <= self.mapper.DST_H - margin):
                continue
            balls.append(det)
            positions.append((mx, my))
        return balls, positions, cue_sticks

    def _update_dynamic_scale(self, balls: list) -> None:
        """Mean ball radius in table px -> zoom-invariant thresholds."""
        radii = []
        for x1, y1, x2, y2, cx, cy, _label, _conf in balls:
            r_img = ((float(x2) - float(x1)) + (float(y2) - float(y1))) / 4.0
            if r_img <= 0.5:
                continue
            tx, ty = self.mapper.map_point(float(cx), float(cy))
            tx2, ty2 = self.mapper.map_point(float(cx) + r_img, float(cy))
            radii.append(math.hypot(tx2 - tx, ty2 - ty))
        if not radii:
            return
        r = float(sum(radii) / len(radii))
        self.ball_radius_table_px = r
        self.contact_distance = r * 2.2
        self.motion_jitter = r * 0.15
        self.pocket_radius = r * 4.5
        self.pocket_outer_radius_px = self.pocket_radius
        self.pocket_inner_radius_px = self.pocket_radius * (30.0 / 52.0)
        self.pocket_still_speed_px = max(self.motion_jitter * 1.5, 0.3)
        self.prediction_error_threshold = max(15.0, r * 2.0)
        self.cue_trajectory_noise_skip_px = max(1.0, self.motion_jitter)
        self.cue_mapping_jump_reset_px = max(80.0, r * 12.0)
        self.cue_contact_distance_px = max(12.0, r * 1.0)

    # ------------------------------------------------------------ shot state

    def _compute_relative_motions(self, objects: list):
        """Per-ball step length; if all balls move alike (camera pan), subtract the mean flow."""
        raw = []
        for tid, x, y, _label in objects:
            if tid in self.prev_positions_motion:
                px, py = self.prev_positions_motion[tid]
                raw.append((tid, float(x) - px, float(y) - py))
        if len(raw) < 2:
            return [(tid, math.hypot(dx, dy)) for tid, dx, dy in raw]
        dxs = [r[1] for r in raw]
        dys = [r[2] for r in raw]
        thr = max((self.motion_jitter * 2.0) ** 2, (self.ball_radius_table_px * 0.08) ** 2, 1e-6)
        if pvariance(dxs) + pvariance(dys) < thr:
            mdx, mdy = float(mean(dxs)), float(mean(dys))
            return [(tid, math.hypot(dx - mdx, dy - mdy)) for tid, dx, dy in raw]
        return [(tid, math.hypot(dx, dy)) for tid, dx, dy in raw]

    def _update_shot_state(self, objects: list) -> None:
        """IDLE -> ACTIVE when the fastest ball beats an adaptive noise threshold; back after it settles."""
        rels = self._compute_relative_motions(objects)
        self._last_rel_motion_by_id = dict(rels)
        motions = [d for _tid, d in rels]
        max_speed = max(motions) if motions else 0.0

        self._frame_median_motions.append(float(median(motions)) if motions else 0.0)
        noise = float(median(self._frame_median_motions))
        self.motion_threshold_adaptive = max(noise * 3.0, self.motion_jitter, 0.4)
        start_thr = max(self.motion_threshold_adaptive * self.shot_speed_start_scale, self.motion_jitter * 2.0, 1.2)
        stop_thr = max(self.motion_threshold_adaptive * self.shot_speed_stop_scale, self.motion_jitter, 0.8)
        if stop_thr >= start_thr:
            stop_thr = start_thr * 0.55

        if self.shot_state == "IDLE":
            if max_speed > start_thr:
                self.shot_state = "ACTIVE"
                self.still_frames = 0
                self._on_shot_start()
        else:
            self.still_frames = self.still_frames + 1 if max_speed < stop_thr else 0
            if self.still_frames > self.shot_still_end_frames:
                self.shot_state = "IDLE"
                self.still_frames = 0
                self._drop_far_pocket_candidates(objects)
                self._shot_end_frame = self.frame_id
                print("[SHOT END]")

        self.shot_active = self.shot_state == "ACTIVE"
        self.prev_positions_motion = {tid: (float(x), float(y)) for tid, x, y, _ in objects}

    def _drop_far_pocket_candidates(self, objects: list) -> None:
        visible = {tid: (float(x), float(y)) for tid, x, y, _ in objects}
        for tid in list(self.pocket_candidates.keys()):
            pos = visible.get(tid) or self.last_positions.get(tid)
            if pos is None or nearest_pocket(pos[0], pos[1])[0] >= self.pocket_outer_radius_px:
                del self.pocket_candidates[tid]

    def _update_ball_motion(self, objects: list, current_ids: set) -> set:
        """Record per-ball step (camera-compensated) and velocity; return ids moving above threshold."""
        moving: set = set()
        for tid, x, y, _label in objects:
            prev = self.prev_positions.get(tid)
            vx, vy = 0.0, 0.0
            if prev is not None:
                dist = self._last_rel_motion_by_id.get(tid)
                if dist is None:
                    dx, dy = x - prev[0], y - prev[1]
                    dist = sqrt(dx * dx + dy * dy)
                vx, vy = float(x - prev[0]), float(y - prev[1])
                if dist > self.motion_threshold_adaptive:
                    moving.add(tid)
                self._last_frame_move[tid] = dist
            else:
                moving.add(tid)
                self._last_frame_move[tid] = 0.0
            self.prev_positions[tid] = (x, y)
            self.prev_velocities[tid] = (vx, vy)
        for tid in current_ids:
            self.last_seen_moving[tid] = tid in moving
        return moving

    # --------------------------------------------------- occlusion & pockets

    def _within_shot_window(self) -> bool:
        return self.shot_active or (self.frame_id - self._shot_end_frame) <= self.shot_grace_frames

    def _clear_track_presence_state(self, tid: int) -> None:
        for d in (self.prev_positions, self.prev_velocities, self.missing_frames, self.last_positions,
                  self.last_seen_moving, self.was_active_when_lost, self.track_labels):
            d.pop(tid, None)

    def _update_occlusion_counters(self, objects: list, current_ids: set) -> None:
        prior = set(self.last_positions) | set(self.missing_frames) | set(self.prev_positions)
        for tid, x, y, label in objects:
            self.missing_frames[tid] = 0
            self.last_positions[tid] = (float(x), float(y))
            self.track_labels[tid] = label
        for tid in prior:
            if tid in current_ids:
                continue
            if tid not in self.last_positions:
                pp = self.prev_positions.get(tid)
                if pp is None:
                    continue
                self.last_positions[tid] = (float(pp[0]), float(pp[1]))
            prev_missing = self.missing_frames.get(tid, 0)
            self.missing_frames[tid] = prev_missing + 1
            if prev_missing == 0:
                self.was_active_when_lost[tid] = self.last_seen_moving.get(tid, False) or self.shot_active
                pos = self.last_positions[tid]
                print(f"[OCCLUDE] track_id={tid} last_pos={pos} dist_to_pocket={nearest_pocket(*pos)[0]:.0f} "
                      f"pocket_radius={self.pocket_radius:.0f} was_active={self.was_active_when_lost[tid]}")

    def _eligible_potted_by_occlusion(self, tid: int) -> bool:
        """Missing long enough, last seen near a pocket, moving when lost, and heading toward the pocket."""
        if self.missing_frames.get(tid, 0) < self.pot_occlusion_min_frames:
            return False
        pos = self.last_positions.get(tid)
        if pos is None:
            return False
        lx, ly = pos
        dist, (px, py) = nearest_pocket(lx, ly)
        if dist >= self.pocket_radius or not self.was_active_when_lost.get(tid, False):
            return False
        vel = self.prev_velocities.get(tid)
        if vel is not None:
            vx, vy = vel
            speed = math.hypot(vx, vy)
            to_x, to_y = px - lx, py - ly
            to_len = math.hypot(to_x, to_y)
            if speed > 1e-3 and to_len > 1e-3:
                if (vx * to_x + vy * to_y) / (speed * to_len) < self.pot_direction_min_alignment:
                    return False
        return True

    def _prune_stale_occlusion_if_far(self, tid: int) -> None:
        """Forget long-missing balls that were nowhere near a pocket."""
        if self.missing_frames.get(tid, 0) < self.pot_far_prune_frames:
            return
        pos = self.last_positions.get(tid)
        if pos is None or nearest_pocket(*pos)[0] > self.pocket_radius * 1.5:
            self._clear_track_presence_state(tid)

    def _confirm_pocket(self, tid: int) -> None:
        if not self._within_shot_window() or tid in self.pocketed_balls:
            return
        self.pocketed_balls.add(tid)
        self.pocket_candidates.pop(tid, None)
        pos = self.last_positions.get(tid)
        if pos is not None:
            self.recently_potted[tid] = {"pos": (float(pos[0]), float(pos[1])), "confirmed_frame": self.frame_id}
        self._clear_track_presence_state(tid)
        self.tracker.remove_track(tid)
        print(f"[POCKET] Ball {tid} confirmed at frame {self.frame_id}")

    def _check_pot_undo(self, objects: list) -> None:
        """A potted ball that reappears at the same spot soon after was a false pot."""
        for tid in [t for t, e in self.recently_potted.items() if self.frame_id - e["confirmed_frame"] > self.pot_undo_window_frames]:
            del self.recently_potted[tid]
        for tid, entry in list(self.recently_potted.items()):
            ex, ey = entry["pos"]
            if any(math.hypot(float(x) - ex, float(y) - ey) <= self.pot_undo_radius_px for _, x, y, _ in objects):
                self.pocketed_balls.discard(tid)
                del self.recently_potted[tid]
                print(f"[POT UNDO] track_id={tid} reappeared near ({ex:.0f},{ey:.0f}) at frame {self.frame_id}")

    def _update_pocket_detection(self, objects: list, current_ids: set) -> None:
        """Visible ball lingering in a pocket zone (then still, deep inside) is potted."""
        if not self.shot_active:
            return
        for tid in list(self.pocket_candidates.keys()):
            if tid in self.pocketed_balls:
                del self.pocket_candidates[tid]
            elif tid not in current_ids:
                if self.pocket_candidates[tid]["confirmed"]:
                    self._confirm_pocket(tid)
                else:
                    del self.pocket_candidates[tid]

        for tid, x, y, _label in objects:
            if tid in self.pocketed_balls:
                continue
            dist = nearest_pocket(float(x), float(y))[0]
            if dist >= self.pocket_outer_radius_px:
                self.pocket_candidates.pop(tid, None)
                continue
            c = self.pocket_candidates.get(tid)
            if c is None:
                c = self.pocket_candidates[tid] = {"frames_in_pocket": 0, "confirmed": False,
                                                   "frames_since_candidate": 0, "inside_pocket_frames": 0}
            c["frames_in_pocket"] += 1
            if dist < self.pocket_inner_radius_px:
                c["inside_pocket_frames"] += 1
            if c["confirmed"]:
                c["frames_since_candidate"] += 1
            elif c["frames_in_pocket"] > self.pocket_candidate_min_frames:
                c["confirmed"] = True
            else:
                continue
            if (c["frames_since_candidate"] >= self.pocket_confirm_wait_frames
                    and c["frames_in_pocket"] > self.pocket_total_in_zone_frames
                    and self._last_frame_move.get(tid, 0.0) < self.pocket_still_speed_px
                    and c["inside_pocket_frames"] >= self.pocket_min_inner_frames):
                self._confirm_pocket(tid)

    def _count_balls_on_table(self, objects: list) -> int:
        """Visible object balls + hidden ones that were still when lost (cue ball excluded)."""
        visible = {tid for tid, _, _, lab in objects if not is_cueball(lab)}
        hidden = sum(
            1 for tid, mf in self.missing_frames.items()
            if mf > 0 and tid not in visible and tid not in self.pocketed_balls
            and not is_cueball(self.track_labels.get(tid, ""))
            and not self.was_active_when_lost.get(tid, False)
        )
        return len(visible) + hidden

    def _stable_ball_count(self, objects: list) -> int:
        raw = self._count_balls_on_table(objects)
        if self._balls_display is None:
            self._balls_display = raw
        elif raw == self._balls_display:
            self._balls_candidate, self._balls_candidate_frames = None, 0
        else:
            if self._balls_candidate == raw:
                self._balls_candidate_frames += 1
            else:
                self._balls_candidate, self._balls_candidate_frames = raw, 1
            if self._balls_candidate_frames >= self.balls_on_table_stable_frames:
                self._balls_display, self._balls_candidate, self._balls_candidate_frames = raw, None, 0
        return self._balls_display

    def _update_rack_detection(self, objects: list) -> None:
        """Many still balls packed together for a while = new rack -> reset pot bookkeeping."""
        balls = [(tid, x, y) for tid, x, y, lab in objects if not is_cueball(lab)]
        if len(balls) < self.rack_min_ball_count:
            self._rack_cluster_frames, self._rack_active = 0, False
            return
        xs = [b[1] for b in balls]
        ys = [b[2] for b in balls]
        spread = math.hypot(max(xs) - min(xs), max(ys) - min(ys))
        still = all(self._last_frame_move.get(tid, 0.0) < self.pocket_still_speed_px * 2.0 for tid, _, _ in balls)
        if spread > self.ball_radius_table_px * self.rack_cluster_spread_multiplier or not still:
            self._rack_cluster_frames, self._rack_active = 0, False
            return
        self._rack_cluster_frames += 1
        if self._rack_cluster_frames >= self.rack_cluster_confirm_frames and not self._rack_active:
            self._rack_active = True
            print(f"[NEW RACK] detected at frame {self.frame_id}")
            self.pocketed_balls.clear()
            self.pocket_candidates.clear()
            self.recently_potted.clear()
            self._reset_occlusion_state()

    # ------------------------------------------------------- cue stick & strike

    def _update_stick_proximity(self, detections: list) -> None:
        """Image space: stick box near the cue ball and moving toward it."""
        ball = next(((float(d[4]), float(d[5])) for d in detections if is_cueball(str(d[6]))), None)
        if ball is None:
            self._reset_stick_proximity()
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
            self._reset_stick_proximity()
            return
        sx, sy = stick
        if math.hypot(sx - bx, sy - by) < self.cue_stick_ball_proximity_px:
            self.cue_near_ball_frames += 1
        else:
            self.cue_near_ball_frames = 0
            self.cue_motion_detected = False
        if self.cue_stick_prev_pos is not None:
            vx, vy = sx - self.cue_stick_prev_pos[0], sy - self.cue_stick_prev_pos[1]
            to_x, to_y = bx - sx, by - sy
            to_len = math.hypot(to_x, to_y)
            if to_len > 1e-3:
                to_x, to_y = to_x / to_len, to_y / to_len
            if math.hypot(vx, vy) >= self.cue_stick_speed_min_px and vx * to_x + vy * to_y > self.cue_stick_motion_dot_min:
                self.cue_motion_detected = True
        self.cue_stick_prev_pos = (sx, sy)

    def _update_active_cue(self, cue_sticks: list, cue_ball) -> None:
        """Pick one stable 'active' stick: instant if touching the cue ball, else after a long candidacy."""
        if self.cue_cooldown_timer > 0:
            self.cue_cooldown_timer -= 1
        closest = None
        if cue_sticks and cue_ball is not None:
            ix, iy = self.mapper.inverse_map_point(*cue_ball)
            tix, tiy = float(ix), float(iy)
            best = float("inf")
            for i, (x1, y1, x2, y2) in enumerate(cue_sticks):
                px, py = closest_point_on_box(x1, y1, x2, y2, (tix, tiy))
                d = math.hypot(px - tix, py - tiy)
                if d < best:
                    best, closest = d, (i, x1, y1, x2, y2, d)
        if closest is None:
            self.active_cue, self.cue_candidate, self.cue_candidate_frames = None, None, 0
            return
        if closest[5] < self.cue_extreme_proximity_px:
            self.active_cue = closest
            self.cue_candidate, self.cue_candidate_frames = None, 0
            self.cue_cooldown_timer = self.cue_cooldown_frames
            return
        if self.cue_cooldown_timer > 0:
            return
        if self.cue_candidate is not None and self.cue_candidate[0] == closest[0]:
            self.cue_candidate_frames += 1
        else:
            self.cue_candidate, self.cue_candidate_frames = closest, 1
        if self.cue_candidate_frames >= self.cue_activation_frames:
            self.active_cue = self.cue_candidate
            self.cue_cooldown_timer = self.cue_cooldown_frames
            self.cue_candidate, self.cue_candidate_frames = None, 0

    def _mark_strike(self, message: str) -> None:
        self.cue_strike_detected = True
        self.cue_strike_frame = self.frame_id
        print(message)

    def _update_soft_strike(self, cue_ball) -> None:
        """Active stick center close to the cue ball for a few frames + small accumulated ball motion."""
        close = False
        if self.active_cue is not None and cue_ball is not None:
            _i, x1, y1, x2, y2, _d = self.active_cue
            ix, iy = self.mapper.inverse_map_point(*cue_ball)
            close = math.hypot((x1 + x2) * 0.5 - float(ix), (y1 + y2) * 0.5 - float(iy)) < self.cue_close_distance_px
        self.cue_close_frames = self.cue_close_frames + 1 if close else 0

        if cue_ball is not None and self.cue_ball_prev_pos is not None:
            self.cue_ball_motion_accum += math.hypot(cue_ball[0] - self.cue_ball_prev_pos[0],
                                                     cue_ball[1] - self.cue_ball_prev_pos[1])
        if self.frame_id % self.cue_ball_motion_window == 0:
            self.cue_ball_motion_accum *= 0.5
        moved = self.cue_ball_motion_accum > max(2.0, self.motion_jitter * 2.0)

        if (not self.cue_strike_detected and not self.soft_strike_detected
                and self.cue_close_frames >= self.cue_close_threshold_frames and moved):
            self.soft_strike_detected = True
            self.cue_ball_motion_accum = 0.0
            self._mark_strike(f"[SOFT STRIKE] Cue strike at frame {self.frame_id}")
        if cue_ball is not None:
            self.cue_ball_prev_pos = cue_ball

    def _update_contact_strike(self, cue_ball) -> None:
        """Active stick box touching the cue ball for a few frames (fast stop shots)."""
        contact = False
        if self.active_cue is not None and cue_ball is not None:
            _i, x1, y1, x2, y2, _d = self.active_cue
            ix, iy = self.mapper.inverse_map_point(*cue_ball)
            tix, tiy = float(ix), float(iy)
            px, py = closest_point_on_box(x1, y1, x2, y2, (tix, tiy))
            contact = math.hypot(px - tix, py - tiy) < self.cue_contact_distance_px
        self.cue_contact_frames = self.cue_contact_frames + 1 if contact else 0
        if not self.cue_strike_detected and self.cue_contact_frames >= self.cue_contact_threshold:
            self.cue_contact_frames = 0
            self._mark_strike(f"[CONTACT STRIKE] at frame {self.frame_id}")

    def _prepare_cue_position(self, cue_ball):
        """Cue ball position this frame; while briefly hidden, predict from decaying velocity."""
        had_predicted_prev = self._cue_last_frame_predicted
        self._cue_had_predicted_prev_frame = had_predicted_prev
        cue_pos = cue_ball
        if cue_ball is not None:
            self.cue_missing_frames = 0
        else:
            self.cue_missing_frames += 1
            if self.cue_prev_pos is not None and self.cue_missing_frames <= self.cue_occlusion_max_predict_frames:
                px, py = self.cue_prev_pos
                vx = self.cue_velocity[0] * self.cue_occlusion_velocity_decay
                vy = self.cue_velocity[1] * self.cue_occlusion_velocity_decay
                self.cue_velocity = (vx, vy)
                if abs(vx) < 20.0 and abs(vy) < 20.0:
                    cue_pos = (px + vx, py + vy)
        if cue_ball is not None and self.cue_prev_pos is not None:
            px, py = self.cue_prev_pos
            jump = math.hypot(cue_ball[0] - px, cue_ball[1] - py)
            if jump > self.prediction_error_threshold and had_predicted_prev:
                self.cue_velocity = (0.0, 0.0)
            else:
                self.cue_velocity = (cue_ball[0] - px, cue_ball[1] - py)
        detected = cue_ball is not None
        self._cue_last_frame_predicted = cue_pos is not None and not detected
        return cue_pos, detected

    def _update_cue_strike_spike(self, cue_pos, detected: bool) -> None:
        """Strike = cue ball speed jumps from near-rest (or well above its recent median)."""
        if cue_pos is None:
            return
        speed = 0.0
        if self.cue_prev_pos is not None:
            speed = math.hypot(cue_pos[0] - self.cue_prev_pos[0], cue_pos[1] - self.cue_prev_pos[1])
            if speed > self.cue_mapping_jump_reset_px and detected:
                # Teleport = mapping glitch / new view, not a strike.
                self._reset_target()
                self.cue_speed_history = []
                self._reset_stick_proximity()
                return
        self.cue_speed_history.append(speed)
        self.cue_speed_history = self.cue_speed_history[-self.cue_speed_history_max:]
        if self.cue_strike_detected:
            return

        hist = self.cue_speed_history
        current = hist[-1]
        prev = hist[-2] if len(hist) >= 2 else 0.0
        prev2 = hist[-3] if len(hist) >= 3 else 0.0
        n = min(16, len(hist) - 1)
        baseline = float(median(hist[:-1][-n:])) if n else 0.0
        small_thr = max(self.motion_jitter, self.cue_soft_shot_speed_min * 0.5, 0.5)

        adaptive_spike = len(hist) >= 4 and current > baseline * 2.0 and current > small_thr
        rest_spike = current > 2.0 and (
            (prev < self.cue_rest_speed_max and current > self.cue_min_speed_px)
            or (current > (prev + prev2) / 2.0 * 1.8 and current - prev > 1.5)
        )
        if adaptive_spike or rest_spike:
            self._mark_strike(f"[STRIKE] Cue strike at frame {self.frame_id}")
        elif self.cue_near_ball_frames > 2 and self.cue_motion_detected and self.cue_soft_shot_speed_min < current < 2.0:
            self._mark_strike(f"[STRIKE] Cue strike (soft proximity) at frame {self.frame_id}")

    def _path_point_ok(self, tx: float, ty: float, last) -> bool:
        """Point must project inside the table quad and not jump far from the last path point."""
        if not self._inside_table_image(*self.mapper.inverse_map_point(tx, ty)):
            return False
        return last is None or math.hypot(tx - last[0], ty - last[1]) <= self.cue_trajectory_max_jump_table_px

    def _update_cue_trajectory(self, cue_pos, detected: bool) -> None:
        """EMA-smoothed cue ball path; only real detections add points."""
        if cue_pos is None:
            return
        prev = self.cue_prev_pos
        if prev is not None:
            step = math.hypot(cue_pos[0] - prev[0], cue_pos[1] - prev[1])
            if detected and self._cue_had_predicted_prev_frame and self.cue_trajectory and step > self.prediction_error_threshold:
                self.cue_smooth_pos = self.cue_trajectory[-1]  # prediction was wrong: snap back
            if step > 1.0:
                self.cue_is_moving = True
                self.cue_still_frames = 0
            else:
                self.cue_still_frames += 1
        else:
            self.cue_is_moving = True
        if self.cue_still_frames >= self.cue_still_threshold:
            self.cue_is_moving = False

        if self.cue_is_moving:
            last = self.cue_trajectory[-1] if self.cue_trajectory else None
            if self.cue_smooth_pos is None:
                candidate = cue_pos
            else:
                a = self.cue_smooth_alpha
                candidate = (a * cue_pos[0] + (1.0 - a) * self.cue_smooth_pos[0],
                             a * cue_pos[1] + (1.0 - a) * self.cue_smooth_pos[1])
            if self._path_point_ok(candidate[0], candidate[1], last):
                self.cue_smooth_pos = candidate
            elif last is not None:
                self.cue_smooth_pos = last

            sp = self.cue_smooth_pos
            if detected and sp is not None:
                too_close = last is not None and math.hypot(sp[0] - last[0], sp[1] - last[1]) < self.cue_trajectory_noise_skip_px
                if not too_close and self._path_point_ok(sp[0], sp[1], last):
                    self.cue_trajectory.append(sp)
                    self.cue_trajectory = self.cue_trajectory[-self.cue_trajectory_max_points:]
        self.cue_prev_pos = cue_pos

    def _update_target_ball(self, objects: list) -> None:
        """After a strike, lock onto the object ball nearest the cue ball and record its path."""
        if not self.shot_active:
            return
        if self.target_ball_id is not None and any(tid == self.target_ball_id and is_cueball(lab) for tid, _, _, lab in objects):
            self._reset_target()

        if self.cue_strike_detected and not self.target_locked:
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
                if best_id is not None and best_d < self.contact_distance:
                    # Stabilized IDs can repeat; the first object with that ID is used (as before).
                    start = next((float(x), float(y)) for tid, x, y, _ in objects if tid == best_id)
                    self.target_ball_id = best_id
                    self.target_locked = True
                    self.target_trajectory = [start]
                    self.target_active = True
                    print(f"[TARGET] Ball {best_id} selected")

        if self.target_active and self.target_ball_id is not None:
            for tid, x, y, lab in objects:
                if tid == self.target_ball_id:
                    if is_cueball(lab):
                        self._reset_target()
                    else:
                        self.target_trajectory.append((float(x), float(y)))
                    break

    # -------------------------------------------------------------- drawing

    def _draw_path(self, img, path: list, color, thickness: int) -> None:
        for (x1, y1), (x2, y2) in zip(path, path[1:]):
            p1 = self.mapper.inverse_map_point(float(x1), float(y1))
            p2 = self.mapper.inverse_map_point(float(x2), float(y2))
            cv2.line(img, p1, p2, color, thickness, cv2.LINE_AA)

    def _draw_overlay(self, out, frame, balls: list, objects: list, moving_ids: set) -> None:
        # Boxes: during a shot, gray out still balls (relies on balls/objects index alignment).
        by_index = self.shot_active and len(balls) == len(objects)
        for i, (x1, y1, x2, y2, _cx, _cy, det_label, _conf) in enumerate(balls):
            if by_index:
                tid, _, _, lab = objects[i]
                color = GRAY if tid not in moving_ids else (WHITE if is_cueball(lab) else GREEN)
            else:
                color = WHITE if is_cueball(det_label) else GREEN
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 1)

        # IDs of moving balls only.
        for tid, x, y, lab in objects:
            if tid not in moving_ids:
                continue
            ix, iy = self.mapper.inverse_map_point(x, y)
            if is_cueball(lab):
                text, color = f"CUE {tid}", WHITE
            else:
                text, color = f"{tid}", GREEN if self.shot_active else YELLOW
            cv2.putText(out, text, (ix, max(0, iy - 8)), FONT, 0.5, color, 2, cv2.LINE_AA)

        if self.target_ball_id is not None:
            self._draw_path(out, self.target_trajectory, RED, 3)

        if self.cue_strike_frame is not None and self.cue_strike_detected and self.frame_id - self.cue_strike_frame < self.cue_strike_duration:
            cv2.putText(out, "CUE STRIKE", (20, 80), FONT, 1.0, YELLOW, 3, cv2.LINE_AA)
        cv2.putText(out, f"SHOT: {self.shot_state}", (20, 40), FONT, 0.8,
                    GREEN if self.shot_active else RED, 2, cv2.LINE_AA)
        cv2.polylines(out, [self.table_polygon_np.reshape((-1, 1, 2))], isClosed=True, color=GREEN, thickness=2)

        if self.show_warped_debug:
            cv2.imshow("warped_table", self.mapper.warp_frame(frame))

        text = f"Balls on table: {self._stable_ball_count(objects)}   Potted: {len(self.pocketed_balls)}"
        (tw, th), _ = cv2.getTextSize(text, FONT, 0.8, 2)
        w = out.shape[1]
        cv2.rectangle(out, (w - tw - 30, 10), (w - 10, 10 + th + 20), (0, 0, 0), -1)
        cv2.putText(out, text, (w - tw - 20, 10 + th + 5), FONT, 0.8, YELLOW, 2, cv2.LINE_AA)
