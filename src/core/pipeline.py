import cv2
import csv
import math
import os
from collections import deque
from math import sqrt
from statistics import mean, median, pvariance

import numpy as np

from detection.yolo_detector import YOLODetector
from preprocessing.table_mapper import TableMapper
from tracking.ball_tracker import BallTracker
from tracking.id_stabilizer import IDStabilizer

class Pipeline:
    def __init__(self, fps: float = 30.0):
        self.fps = float(fps) if fps and fps > 1e-6 else 30.0
        self.shot_grace_seconds = 5.0
        self.shot_grace_frames = int(round(self.fps * self.shot_grace_seconds))
        self._shot_end_frame = -10**9  # far in the past; no shot has ended yet
        self.preprocessor = None
        self.mapper = TableMapper(debug=False)
        self.homography_ready = False
        self.detector = YOLODetector(debug=False)
        self.tracker = BallTracker()
        self.id_stabilizer = IDStabilizer(debug=False)
        self.frame_id = 0

        self.log_path = os.path.join("outputs", "logs", "detections.csv")
        os.makedirs(os.path.dirname(self.log_path), exist_ok=True)
        self._csv_file = open(self.log_path, "a", newline="", encoding="utf-8")
        self._csv_writer = csv.writer(self._csv_file)

        if self._csv_file.tell() == 0:
            self._csv_writer.writerow(["frame_id", "ball_id", "x", "y", "label"])

        self._prev_gray = None
        self.scene_change_threshold = 30.0
        self.show_warped_debug = False
        self.debug_ui = False
        self.draw_cue_stick_debug = True

        # Active cue stick (from the same YOLO pass, class "cue"): stability + cooldown, single overlay
        self.active_cue: tuple[int, float, float, float, float, float] | None = None
        self.active_cue_id: int | None = None
        self.cue_candidate: tuple[int, float, float, float, float, float] | None = None
        self.cue_candidate_frames = 0
        self.cue_activation_frames = int(3 * 30)
        self.cue_cooldown_frames = int(2 * 30)
        self.cue_cooldown_timer = 0
        self.cue_extreme_proximity_px = 30.0

        # Soft strike: active cue proximity (image px) + tiny cue-ball motion (table px)
        self.soft_strike_detected = False
        self.cue_close_frames = 0
        self.cue_close_threshold_frames = 2
        self.cue_close_distance_px = 45.0
        self.cue_ball_prev_pos: tuple[float, float] | None = None
        self.cue_ball_motion_accum = 0.0
        self.cue_ball_motion_window = 5

        # Contact strike: active cue box vs ball in image space (fast stop shots)
        self.cue_contact_frames = 0
        self.cue_contact_threshold = 2
        self.cue_contact_distance_px = 20.0

        self.prev_positions: dict = {}
        self.prev_velocities: dict = {}
        self.missing_tracks: dict = {}  # legacy; cleared with pocket / pot cleanup
        self.missing_threshold = 8  # unused for potted; kept for compatibility

        # Occlusion-aware "potted" (table space): long miss + near pocket + motion/shot
        self.missing_frames: dict[int, int] = {}
        self.last_positions: dict[int, tuple[float, float]] = {}
        self.last_seen_moving: dict[int, bool] = {}
        self.was_active_when_lost: dict[int, bool] = {}
        self.track_labels: dict[int, str] = {}
        self.person_covered_during_loss: dict[int, bool] = {}
        self.table_covered_by_person = False
        self.pot_occlusion_min_frames = 31  # require > 30 (~1 s at 30 FPS)
        self.pot_far_prune_frames = 200  # drop stale occlusion state if nowhere near pocket
        self.occlusion_pot_detection_enabled = True  # re-enabled now that undo exists

        # Shot detection: camera-compensated ball motion (table space)
        self.prev_positions_motion: dict = {}
        self.motion_threshold_px = 2.5  # floor; adaptive value preferred
        self.motion_strong_threshold_px = 5.0  # legacy; use motion_threshold_adaptive
        self.motion_threshold_adaptive = 2.5
        self.motion_noise_history_frames = 15
        self._frame_median_motions: deque[float] = deque(
            maxlen=self.motion_noise_history_frames
        )
        self._last_rel_motion_by_id: dict[int, float] = {}
        self._camera_pan_active = False
        self.shot_state = "IDLE"  # "IDLE" | "ACTIVE"
        self.still_frames = 0
        self.shot_active = False  # synced from shot_state for downstream code
        self.total_shots = 0
        # Hysteresis vs adaptive noise floor (table px per processed frame)
        self.shot_speed_start_scale = 1.6
        self.shot_speed_stop_scale = 0.85
        self.shot_still_end_frames = 15

        self._balls_on_table_display: int | None = None
        self._balls_on_table_candidate: int | None = None
        self._balls_on_table_candidate_frames = 0
        self.balls_on_table_stable_frames = 10  # ~1/3s at 30fps before the shown count changes

        self.rack_cluster_confirm_frames = 15  # ~0.5s at 30fps, sustained
        self.rack_cluster_spread_multiplier = 12.0  # x ball_radius_table_px
        self.rack_min_ball_count = 10  # tune to your actual rack size
        self._rack_cluster_frames = 0
        self._rack_active = False  # latch: prevents re-firing while still clustered

        self.motion_jitter_px_idle = 3.0
        self.motion_jitter_px_active = 1.0

        self.draw_track_text_only_when_moving = True
        self.track_text_move_threshold_px = 3.0  # overridden by motion_threshold_adaptive

        # Dynamic scale from mean ball bbox (table px); updated each frame
        self.ball_radius_table_px = 12.0
        self.contact_distance = 25.0
        self.motion_jitter = 1.8
        self.collision_distance = 30.0
        self.pocket_radius = 54.0
        self.pot_direction_min_alignment = 0.35  # cosine similarity, -1..1
        self.recently_potted: dict[int, dict] = {}  # track_id -> {"pos": (x,y), "confirmed_frame": int}
        self.pot_undo_window_frames = int(round(self.fps * 3.0))
        self.pot_undo_radius_px = (
            self.ball_radius_table_px * 2.0 if self.ball_radius_table_px else 40.0
        )

        self.table_margin = 20
        self.detection_box_min = 8
        self.detection_box_max = 60
        self.detection_min_confidence = 0.5

        # Cue ball strike (start-from-rest, table space) + yellow trajectory (visual)
        self.cue_speed_history: list[float] = []
        self.cue_prev_pos: tuple[float, float] | None = None
        self.cue_velocity = (0.0, 0.0)
        self.cue_missing_frames = 0
        self.cue_occlusion_max_predict_frames = 5
        self.cue_occlusion_velocity_decay = 0.85
        self.cue_is_moving = False
        self.cue_still_frames = 0
        self.cue_still_threshold = 6
        self.cue_strike_frame: int | None = None
        self.cue_strike_detected = False
        self.cue_strike_duration = 20
        self.cue_rest_speed_max = 1.5
        self.cue_min_speed_px = 4.0
        self.cue_speed_history_max = 32
        self.cue_trajectory: list[tuple[float, float]] = []
        self.cue_trajectory_max_points = 100
        self.cue_mapping_jump_reset_px = 150.0
        self.prediction_error_threshold = 25.0  # scaled per frame when r known
        self._cue_last_frame_predicted = False
        self._cue_had_predicted_prev_frame = False
        self.cue_trajectory_noise_skip_px = 2.0
        self.cue_smooth_pos: tuple[float, float] | None = None
        self.cue_smooth_alpha = 0.7  # higher = more responsive
        # Manual table initialization (4 clicks, once per video)
        self.table_polygon: list[tuple[float, float]] | None = None
        self.table_polygon_np: np.ndarray | None = None
        self.click_points: list[tuple[int, int]] = []
        self.table_initialized = False
        self.cue_trajectory_max_jump_table_px = 75.0

        # Soft push shot: cue stick near cue ball (image space) + small ball motion
        self.cue_near_ball_frames = 0
        self.cue_motion_detected = False
        self.cue_stick_prev_pos: tuple[float, float] | None = None
        self.cue_stick_ball_proximity_px = 40.0
        self.cue_soft_shot_speed_min = 1.0
        self.cue_stick_aspect_ratio_min = 2.2
        self.cue_stick_motion_dot_min = 0.5
        self.cue_stick_speed_min_px = 0.3

        # Pocket detection (table space; commit + no-return)
        self.pocket_candidates: dict = {}
        self.pocketed_balls: set = set()
        self._last_frame_move: dict[int, float] = {}
        self.pocket_outer_radius_px = 52.0
        self.pocket_inner_radius_px = 30.0
        self.debug_pocket_radii = False
        self.pocket_candidate_min_frames = 5  # trigger when frames_in_pocket > this
        self.pocket_confirm_wait_frames = 10
        self.pocket_total_in_zone_frames = 15
        self.pocket_still_speed_px = 2.0
        self.pocket_min_inner_frames = 5

        # Target ball: closest object ball to cue at strike moment (table space; proximity)
        self.target_ball_id = None
        self.target_locked = False
        self.target_start_pos: tuple[float, float] | None = None
        self.target_trajectory: list[tuple[float, float]] = []
        self.target_active = False

    def _reset_active_cue_ui(self) -> None:
        self.active_cue = None
        self.active_cue_id = None
        self.cue_candidate = None
        self.cue_candidate_frames = 0
        self.cue_cooldown_timer = 0

    def _update_dynamic_scale_from_detections(self, filtered_detections: list) -> None:
        """Mean ball radius in table px from image bboxes; zoom-invariant thresholds."""
        if self.mapper.H is None or not filtered_detections:
            return

        radii: list[float] = []
        for det in filtered_detections:
            if len(det) == 8:
                x1, y1, x2, y2 = float(det[0]), float(det[1]), float(det[2]), float(det[3])
                cx, cy = float(det[4]), float(det[5])
            else:
                x1, y1, x2, y2 = float(det[0]), float(det[1]), float(det[2]), float(det[3])
                cx = (x1 + x2) * 0.5
                cy = (y1 + y2) * 0.5
            r_img = ((x2 - x1) + (y2 - y1)) / 4.0
            if r_img <= 0.5:
                continue
            tx, ty = self.mapper.map_point(cx, cy)
            tx2, ty2 = self.mapper.map_point(cx + r_img, cy)
            d = math.hypot(tx2 - tx, ty2 - ty)
            radii.append(d)

        if not radii:
            return

        r = float(sum(radii) / len(radii))
        self.ball_radius_table_px = r
        self.contact_distance = r * 2.2
        self.motion_jitter = r * 0.15
        self.collision_distance = r * 2.5
        self.pocket_radius = r * 4.5
        self.pocket_outer_radius_px = self.pocket_radius
        self.pocket_inner_radius_px = self.pocket_radius * (30.0 / 52.0)
        self.pocket_still_speed_px = max(self.motion_jitter * 1.5, 0.3)
        self.prediction_error_threshold = max(15.0, r * 2.0)
        self.cue_trajectory_noise_skip_px = max(1.0, self.motion_jitter)
        self.cue_mapping_jump_reset_px = max(80.0, r * 12.0)
        self.cue_contact_distance_px = max(12.0, r * 1.0)

    def _compute_relative_motions(
        self,
        stabilized_objects: list,
        active_set: set,
        prev_map: dict,
    ) -> tuple[list[tuple[int, float]], bool]:
        """Per-ball step length; subtract mean flow when variance is low (camera pan)."""
        dxs: list[float] = []
        dys: list[float] = []
        raw: list[tuple[int, float, float, float, float]] = []

        for tid, x, y, _label in stabilized_objects:
            if tid not in active_set:
                continue
            fx, fy = float(x), float(y)
            if tid not in prev_map:
                continue
            px, py = prev_map[tid]
            dx = fx - px
            dy = fy - py
            dxs.append(dx)
            dys.append(dy)
            raw.append((tid, fx, fy, px, py))

        if not raw:
            return [], False

        if len(dxs) < 2:
            rels = [
                (tid, math.hypot(fx - px, fy - py))
                for tid, fx, fy, px, py in raw
            ]
            return rels, False

        mean_dx = float(mean(dxs))
        mean_dy = float(mean(dys))
        var_x = pvariance(dxs)
        var_y = pvariance(dys)
        thr = max(
            (self.motion_jitter * 2.0) ** 2,
            (self.ball_radius_table_px * 0.08) ** 2,
            1e-6,
        )
        camera_pan = (var_x + var_y) < thr

        rels: list[tuple[int, float]] = []
        for tid, fx, fy, px, py in raw:
            dx = fx - px
            dy = fy - py
            if camera_pan:
                rel = math.hypot(dx - mean_dx, dy - mean_dy)
            else:
                rel = math.hypot(dx, dy)
            rels.append((tid, rel))
        return rels, camera_pan

    def _update_robust_shot_detection(
        self, stabilized_objects: list, active_set: set
    ) -> None:
        """Shot IDLE/ACTIVE from max ball speed vs adaptive start/stop thresholds (state machine)."""
        rels, self._camera_pan_active = self._compute_relative_motions(
            stabilized_objects, active_set, self.prev_positions_motion
        )
        self._last_rel_motion_by_id = {tid: d for tid, d in rels}

        motions = [d for _tid, d in rels]
        max_ball_speed = max(motions) if motions else 0.0

        frame_med = float(median(motions)) if motions else 0.0
        self._frame_median_motions.append(frame_med)
        noise_level = (
            float(median(self._frame_median_motions))
            if self._frame_median_motions
            else frame_med
        )
        self.motion_threshold_adaptive = max(
            noise_level * 3.0, self.motion_jitter, 0.4
        )

        start_threshold = max(
            self.motion_threshold_adaptive * self.shot_speed_start_scale,
            self.motion_jitter * 2.0,
            1.2,
        )
        stop_threshold = max(
            self.motion_threshold_adaptive * self.shot_speed_stop_scale,
            self.motion_jitter * 1.0,
            0.8,
        )
        if stop_threshold >= start_threshold:
            stop_threshold = start_threshold * 0.55

        if self.shot_state == "IDLE":
            if max_ball_speed > start_threshold:
                self.shot_state = "ACTIVE"
                self.still_frames = 0
                self.total_shots += 1
                self.cue_trajectory = []
                self.cue_smooth_pos = None
                self.cue_still_frames = 0
                self.cue_velocity = (0.0, 0.0)
                self.cue_is_moving = False
                self.cue_speed_history = []
                self.cue_prev_pos = None
                self.cue_missing_frames = 0
                self._cue_last_frame_predicted = False
                self._cue_had_predicted_prev_frame = False
                self.cue_strike_detected = False
                self.cue_strike_frame = None
                self.soft_strike_detected = False
                self.cue_close_frames = 0
                self.cue_ball_prev_pos = None
                self.cue_ball_motion_accum = 0.0
                self.cue_contact_frames = 0
                self.target_ball_id = None
                self.target_locked = False
                self.target_start_pos = None
                self.target_trajectory = []
                self.target_active = False
                self.cue_near_ball_frames = 0
                self.cue_motion_detected = False
                self.cue_stick_prev_pos = None
                self._reset_active_cue_ui()
                self._shot_end_frame = -10**9
                print("[SHOT START]")
        elif self.shot_state == "ACTIVE":
            if max_ball_speed < stop_threshold:
                self.still_frames += 1
            else:
                self.still_frames = 0

            if self.still_frames > self.shot_still_end_frames:
                self.shot_state = "IDLE"
                self.still_frames = 0
                visible_pos = {
                    tid: (float(x), float(y))
                    for tid, x, y, _label in stabilized_objects
                }
                for tid in list(self.pocket_candidates.keys()):
                    pos = visible_pos.get(tid)
                    if pos is None:
                        pos = self.last_positions.get(tid)
                    if pos is None:
                        del self.pocket_candidates[tid]
                        continue
                    _d, near_outer, _inside = self._pocket_dist_and_zones(
                        float(pos[0]), float(pos[1])
                    )
                    if not near_outer:
                        del self.pocket_candidates[tid]
                self._shot_end_frame = self.frame_id
                print("[SHOT END]")

        self.shot_active = self.shot_state == "ACTIVE"

        self.prev_positions_motion = {
            tid: (float(x), float(y))
            for tid, x, y, _label in stabilized_objects
        }

    @staticmethod
    def _table_pocket_centers() -> list[tuple[float, float]]:
        """Six pocket centers in table (DST) coordinates."""
        w, h = TableMapper.DST_W, TableMapper.DST_H
        return [
            (0.0, 0.0),
            (w / 2, 0.0),
            (w, 0.0),
            (w, h),
            (w / 2, h),
            (0.0, h),
        ]

    def _distance(self, x1: float, y1: float, x2: float, y2: float) -> float:
        return ((x1 - x2) ** 2 + (y1 - y2) ** 2) ** 0.5

    @staticmethod
    def _box_to_point(
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        target: tuple[float, float],
    ) -> tuple[float, float]:
        """Closest point on axis-aligned box to target (cue tip side vs box center)."""
        lo_x, hi_x = (x1, x2) if x1 <= x2 else (x2, x1)
        lo_y, hi_y = (y1, y2) if y1 <= y2 else (y2, y1)
        tx, ty = target
        px = min(max(tx, lo_x), hi_x)
        py = min(max(ty, lo_y), hi_y)
        return (px, py)

    def _nearest_pocket_distance(self, tx: float, ty: float) -> float:
        dmin = float("inf")
        for px, py in self._table_pocket_centers():
            d = sqrt((tx - px) ** 2 + (ty - py) ** 2)
            if d < dmin:
                dmin = d
        return dmin

    def _nearest_pocket_center(self, tx: float, ty: float) -> tuple[float, float] | None:
        best = None
        best_d = float("inf")
        for px, py in self._table_pocket_centers():
            d = math.hypot(tx - px, ty - py)
            if d < best_d:
                best_d = d
                best = (px, py)
        return best

    def _sync_table_polygon_from_mapper(self) -> None:
        """(Legacy) Image-space table quad from homography inverse of DST corners."""
        if self.mapper.H is None:
            self.table_polygon = None
            self.table_polygon_np = None
            return
        w, h = float(self.mapper.DST_W), float(self.mapper.DST_H)
        quad_tb = [(0.0, 0.0), (w, 0.0), (w, h), (0.0, h)]
        self.table_polygon = [
            (
                float(self.mapper.inverse_map_point(tx, ty)[0]),
                float(self.mapper.inverse_map_point(tx, ty)[1]),
            )
            for tx, ty in quad_tb
        ]
        self.table_polygon_np = np.array(self.table_polygon, dtype=np.int32)

    def mouse_callback(self, event: int, x: int, y: int, flags=None, param=None) -> None:
        """OpenCV mouse callback: collect 4 corners, then lock table forever."""
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        if self.table_initialized:
            return
        if len(self.click_points) >= 4:
            return

        self.click_points.append((int(x), int(y)))
        print(f"[CLICK] Point {len(self.click_points)}: {(int(x), int(y))}")

        if len(self.click_points) < 4:
            return

        pts = np.array(self.click_points, dtype=np.float32).reshape(4, 2)
        pts = self.mapper.order_points(pts)
        self.mapper.set_manual_corners(pts)

        self.table_polygon = [(float(px), float(py)) for px, py in pts]
        self.table_polygon_np = pts.astype(np.int32)
        self.table_initialized = True
        self.homography_ready = True
        print("✅ Table initialized and locked")

    def is_inside_table(self, x: float, y: float) -> bool:
        """Return True if image point (x, y) lies inside the table quadrilateral."""
        if self.table_polygon_np is None:
            return True
        if (
            len(self.table_polygon_np.shape) != 2
            or self.table_polygon_np.shape[1] != 2
        ):
            return True
        try:
            return (
                cv2.pointPolygonTest(
                    self.table_polygon_np,
                    (float(x), float(y)),
                    False,
                )
                >= 0
            )
        except cv2.error:
            return True

    def _cue_trajectory_point_acceptable(
        self,
        tx: float,
        ty: float,
        last_path_point: tuple[float, float] | None,
    ) -> bool:
        """Table-space point must project inside table polygon and not spike from last path sample."""
        if self.mapper.H is None:
            return True
        if self.table_polygon_np is None:
            return True
        ix, iy = self.mapper.inverse_map_point(tx, ty)
        if not self.is_inside_table(float(ix), float(iy)):
            return False
        if last_path_point is not None:
            d = math.hypot(tx - last_path_point[0], ty - last_path_point[1])
            if d > float(self.cue_trajectory_max_jump_table_px):
                return False
        return True

    def _clear_track_presence_state(self, track_id: int) -> None:
        """Remove per-track occlusion / velocity keys (not tracker state)."""
        self.prev_positions.pop(track_id, None)
        self.prev_velocities.pop(track_id, None)
        self.missing_tracks.pop(track_id, None)
        self.missing_frames.pop(track_id, None)
        self.last_positions.pop(track_id, None)
        self.last_seen_moving.pop(track_id, None)
        self.was_active_when_lost.pop(track_id, None)
        self.track_labels.pop(track_id, None)
        self.person_covered_during_loss.pop(track_id, None)

    def _update_occlusion_counters(
        self, stabilized_objects: list, current_ids: set[int]
    ) -> None:
        """Visible tracks reset miss count; others accumulate (temporary occlusion)."""
        prior_tracked = (
            set(self.last_positions.keys())
            | set(self.missing_frames.keys())
            | set(self.prev_positions.keys())
        )

        for tid, x, y, label in stabilized_objects:
            self.missing_frames[tid] = 0
            self.last_positions[tid] = (float(x), float(y))
            self.track_labels[tid] = label

        for tid in prior_tracked:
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
                self.was_active_when_lost[tid] = (
                    self.last_seen_moving.get(tid, False) or self.shot_active
                )
                self.person_covered_during_loss[tid] = self.table_covered_by_person
                pos = self.last_positions.get(tid)
                dist = (
                    self._nearest_pocket_distance(*pos) if pos else float("inf")
                )
                print(
                    f"[OCCLUDE] track_id={tid} last_pos={pos} dist_to_pocket={dist:.0f} "
                    f"pocket_radius={self.pocket_radius:.0f} "
                    f"was_active={self.was_active_when_lost[tid]}"
                )
            elif self.table_covered_by_person:
                self.person_covered_during_loss[tid] = True

    def _eligible_potted_by_occlusion(self, track_id: int) -> bool:
        """True if long miss, last seen near a pocket, and motion or active shot."""
        if not self.occlusion_pot_detection_enabled:
            return False
        mf = self.missing_frames.get(track_id, 0)
        if mf < self.pot_occlusion_min_frames:
            return False
        pos = self.last_positions.get(track_id)
        if pos is None:
            return False
        lx, ly = pos
        if self._nearest_pocket_distance(lx, ly) >= float(self.pocket_radius):
            return False
        if not self.was_active_when_lost.get(track_id, False):
            return False
        if self.person_covered_during_loss.get(track_id, False):
            return False
        vel = self.prev_velocities.get(track_id)
        if vel is not None:
            vx, vy = vel
            speed = math.hypot(vx, vy)
            if speed > 1e-3:
                nearest = self._nearest_pocket_center(lx, ly)
                if nearest is not None:
                    px, py = nearest
                    to_px, to_py = px - lx, py - ly
                    to_len = math.hypot(to_px, to_py)
                    if to_len > 1e-3:
                        dot = (vx * to_px + vy * to_py) / (speed * to_len)
                        if dot < self.pot_direction_min_alignment:
                            return False
        return True

    def _within_shot_window(self) -> bool:
        if self.shot_active:
            return True
        return (self.frame_id - self._shot_end_frame) <= self.shot_grace_frames

    def _count_balls_on_table(self, stabilized_objects: list) -> int:
        """Visible balls + occluded balls that were stationary when last seen
        (assumed still on table). Excludes confirmed pots and balls that were
        moving when they disappeared (assumed potted/gone, even pre-confirm).
        Cueball is never counted."""
        visible_ids = {
            tid for tid, _, _, label in stabilized_objects
            if not self._is_cueball_label(label)
        }
        count = len(visible_ids)
        for tid, mf in self.missing_frames.items():
            if tid in visible_ids or tid in self.pocketed_balls:
                continue
            if mf <= 0:
                continue
            if self._is_cueball_label(self.track_labels.get(tid, "")):
                continue
            if not self.was_active_when_lost.get(tid, False):
                count += 1
        return count

    def _stable_balls_on_table(self, stabilized_objects: list) -> int:
        raw = self._count_balls_on_table(stabilized_objects)
        if self._balls_on_table_display is None:
            self._balls_on_table_display = raw
            return raw
        if raw == self._balls_on_table_display:
            self._balls_on_table_candidate = None
            self._balls_on_table_candidate_frames = 0
            return self._balls_on_table_display
        if self._balls_on_table_candidate == raw:
            self._balls_on_table_candidate_frames += 1
        else:
            self._balls_on_table_candidate = raw
            self._balls_on_table_candidate_frames = 1
        if self._balls_on_table_candidate_frames >= self.balls_on_table_stable_frames:
            self._balls_on_table_display = raw
            self._balls_on_table_candidate = None
            self._balls_on_table_candidate_frames = 0
        return self._balls_on_table_display

    def _update_rack_detection(self, stabilized_objects: list) -> None:
        ball_positions = [
            (tid, x, y) for tid, x, y, label in stabilized_objects
            if not self._is_cueball_label(label)
        ]
        if len(ball_positions) < self.rack_min_ball_count:
            self._rack_cluster_frames = 0
            self._rack_active = False
            return

        xs = [p[1] for p in ball_positions]
        ys = [p[2] for p in ball_positions]
        spread = math.hypot(max(xs) - min(xs), max(ys) - min(ys))
        max_spread = self.ball_radius_table_px * self.rack_cluster_spread_multiplier

        all_still = all(
            self._last_frame_move.get(tid, 0.0) < self.pocket_still_speed_px * 2.0
            for tid, _, _ in ball_positions
        )

        if spread <= max_spread and all_still:
            self._rack_cluster_frames += 1
        else:
            self._rack_cluster_frames = 0
            self._rack_active = False
            return

        if (
            self._rack_cluster_frames >= self.rack_cluster_confirm_frames
            and not self._rack_active
        ):
            self._rack_active = True
            self._on_new_rack_detected()

    def _on_new_rack_detected(self) -> None:
        print(f"[NEW RACK] detected at frame {self.frame_id}")
        self.pocketed_balls.clear()
        self.pocket_candidates.clear()
        self.recently_potted.clear()
        self.missing_frames.clear()
        self.last_positions.clear()
        self.last_seen_moving.clear()
        self.was_active_when_lost.clear()
        self.track_labels.clear()
        self.person_covered_during_loss.clear()
        self._balls_on_table_display = None
        self._balls_on_table_candidate = None
        self._balls_on_table_candidate_frames = 0

    def _prune_stale_occlusion_if_far(self, track_id: int) -> None:
        """After long miss, if ball was nowhere near a pocket, drop ghost state (no [POTTED])."""
        if self.missing_frames.get(track_id, 0) < self.pot_far_prune_frames:
            return
        pos = self.last_positions.get(track_id)
        if pos is None:
            self._clear_track_presence_state(track_id)
            return
        lx, ly = pos
        if self._nearest_pocket_distance(lx, ly) <= float(self.pocket_radius) * 1.5:
            return
        self._clear_track_presence_state(track_id)

    def _pocket_dist_and_zones(self, tx, ty):
        """
        Returns:
            dist_to_nearest_pocket,
            near_outer (bool),
            inside_pocket (bool)
        """

        if self.mapper.H is None:
            return float("inf"), False, False

        pockets = self._table_pocket_centers()

        min_dist = float("inf")

        for px, py in pockets:
            dist = ((tx - px) ** 2 + (ty - py) ** 2) ** 0.5
            if dist < min_dist:
                min_dist = dist

        near_outer = min_dist < self.pocket_outer_radius_px
        inside_pocket = min_dist < self.pocket_inner_radius_px

        return min_dist, near_outer, inside_pocket

    def _near_pocket(self, tx: float, ty: float) -> bool:
        if self.mapper.H is None:
            return False
        return self._nearest_pocket_distance(tx, ty) <= self.pocket_outer_radius_px

    @staticmethod
    def _normalize_det_label(label: str) -> str:
        return label.lower().replace(" ", "").replace("-", "_")

    @staticmethod
    def _is_cueball_label(label: str) -> bool:
        """True for the white cue ball. Does not match the cue-stick class 'cue'."""
        n = Pipeline._normalize_det_label(label)
        return n in ("cueball", "cue_ball", "white", "whiteball", "white_ball")

    @staticmethod
    def _is_cue_stick_label(label: str) -> bool:
        """True for YOLO class 'cue' (the stick), not 'cueball'."""
        return Pipeline._normalize_det_label(label) == "cue"

    @staticmethod
    def _draw_detection_boxes(
        frame,
        detections: list,
        shot_active: bool = False,
        moving_ids: set | None = None,
        stabilized_objects: list | None = None,
    ) -> None:
        moving_ids = moving_ids if moving_ids is not None else set()
        use_track_index = (
            shot_active
            and stabilized_objects is not None
            and len(detections) == len(stabilized_objects)
        )

        for i, det in enumerate(detections):
            if len(det) == 8:
                x1, y1, x2, y2 = int(det[0]), int(det[1]), int(det[2]), int(det[3])
                det_label = str(det[6])
            else:
                x1, y1, x2, y2 = int(det[0]), int(det[1]), int(det[2]), int(det[3])
                det_label = str(det[4])

            if use_track_index:
                tid, _, _, tr_label = stabilized_objects[i]
                lbl = str(tr_label)
                if tid not in moving_ids:
                    color = (100, 100, 100)
                elif Pipeline._is_cueball_label(lbl):
                    color = (255, 255, 255)
                else:
                    color = (0, 255, 0)
            else:
                is_cue = Pipeline._is_cueball_label(det_label)
                color = (255, 255, 255) if is_cue else (0, 255, 0)

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1)

    def _find_cue_table_pos(self, stabilized_objects: list) -> tuple[float, float, str] | None:
        for _tid, x, y, lab in stabilized_objects:
            if self._is_cueball_label(lab):
                return float(x), float(y), str(lab)
        return None

    @staticmethod
    def _detection_center_and_label(det: tuple) -> tuple[float, float, str]:
        if len(det) >= 8:
            return float(det[4]), float(det[5]), str(det[6])
        x1, y1, x2, y2 = float(det[0]), float(det[1]), float(det[2]), float(det[3])
        return (x1 + x2) * 0.5, (y1 + y2) * 0.5, str(det[4])

    def _find_cue_ball_image_center(self, detections: list) -> tuple[float, float] | None:
        for det in detections:
            _cx, _cy, label = self._detection_center_and_label(det)
            if self._is_cueball_label(label):
                return _cx, _cy
        return None

    def _update_cue_stick_proximity(self, detections: list) -> None:
        ball = self._find_cue_ball_image_center(detections)
        if ball is None:
            self.cue_near_ball_frames = 0
            self.cue_motion_detected = False
            self.cue_stick_prev_pos = None
            return

        bx, by = ball
        stick: tuple[float, float] | None = None
        best_d = float("inf")
        for det in detections:
            if len(det) < 6:
                continue
            x1, y1, x2, y2 = float(det[0]), float(det[1]), float(det[2]), float(det[3])
            _cx, _cy, label = self._detection_center_and_label(det)
            if not self._is_cue_stick_label(label):
                continue
            px, py = self._box_to_point(x1, y1, x2, y2, (bx, by))
            d = math.hypot(px - bx, py - by)
            if d < best_d:
                best_d = d
                stick = (px, py)
        if stick is None:
            self.cue_near_ball_frames = 0
            self.cue_motion_detected = False
            self.cue_stick_prev_pos = None
            return

        sx, sy = stick
        dist_sb = math.hypot(sx - bx, sy - by)
        if dist_sb < self.cue_stick_ball_proximity_px:
            self.cue_near_ball_frames += 1
        else:
            self.cue_near_ball_frames = 0
            self.cue_motion_detected = False

        if self.cue_stick_prev_pos is not None:
            psx, psy = self.cue_stick_prev_pos
            vx, vy = sx - psx, sy - psy
            to_x, to_y = bx - sx, by - sy
            to_len = math.hypot(to_x, to_y)
            if to_len > 1e-3:
                to_x /= to_len
                to_y /= to_len
            v_mag = math.hypot(vx, vy)
            if v_mag >= self.cue_stick_speed_min_px and vx * to_x + vy * to_y > self.cue_stick_motion_dot_min:
                self.cue_motion_detected = True

        self.cue_stick_prev_pos = (sx, sy)

    def _find_closest_cue_detection(
        self, cue_detections: list, stabilized_objects: list
    ) -> tuple[int, float, float, float, float, float] | None:
        """Index + box + image-space distance (closest point on box ↔ cue ball in image)."""
        if not cue_detections:
            return None
        cue_ball = None
        for _tid, x, y, label in stabilized_objects:
            if self._is_cueball_label(label):
                cue_ball = (float(x), float(y))
                break
        if cue_ball is None:
            return None
        btx, bty = cue_ball
        if self.mapper.H is None:
            x1, y1, x2, y2, *_r = cue_detections[0]
            return (0, float(x1), float(y1), float(x2), float(y2), float("inf"))

        ix, iy = self.mapper.inverse_map_point(btx, bty)
        tix, tiy = float(ix), float(iy)
        min_dist = float("inf")
        best: tuple[int, float, float, float, float, float] | None = None
        for i, det in enumerate(cue_detections):
            x1, y1, x2, y2 = float(det[0]), float(det[1]), float(det[2]), float(det[3])
            px, py = self._box_to_point(x1, y1, x2, y2, (tix, tiy))
            d = math.hypot(px - tix, py - tiy)
            if d < min_dist:
                min_dist = d
                best = (i, x1, y1, x2, y2, d)
        return best

    def _update_active_cue_stability(
        self, cue_detections: list, stabilized_objects: list
    ) -> None:
        """Single stable active cue: extreme override, else candidate countdown + cooldown lock."""
        if self.cue_cooldown_timer > 0:
            self.cue_cooldown_timer -= 1

        closest = self._find_closest_cue_detection(cue_detections, stabilized_objects)
        if closest is None:
            self.active_cue = None
            self.active_cue_id = None
            self.cue_candidate = None
            self.cue_candidate_frames = 0
            return

        i, x1, y1, x2, y2, dist = closest
        extreme = dist < self.cue_extreme_proximity_px

        if extreme:
            self.active_cue = closest
            self.active_cue_id = i
            self.cue_candidate = None
            self.cue_candidate_frames = 0
            self.cue_cooldown_timer = self.cue_cooldown_frames
            return

        if self.cue_cooldown_timer <= 0:
            if self.cue_candidate is not None and self.cue_candidate[0] == i:
                self.cue_candidate_frames += 1
            else:
                self.cue_candidate = closest
                self.cue_candidate_frames = 1

            if (
                self.cue_candidate is not None
                and self.cue_candidate_frames >= self.cue_activation_frames
            ):
                self.active_cue = self.cue_candidate
                self.active_cue_id = self.cue_candidate[0]
                self.cue_cooldown_timer = self.cue_cooldown_frames
                self.cue_candidate = None
                self.cue_candidate_frames = 0

    def _update_soft_strike_active_cue(self, stabilized_objects: list) -> None:
        """Strike without speed spike: stable active cue very close + small cue-ball nudge."""
        cue_ball = None
        for _tid, x, y, label in stabilized_objects:
            if self._is_cueball_label(label):
                cue_ball = (float(x), float(y))
                break

        cue_is_close = False
        if self.active_cue is not None and cue_ball is not None:
            _ai, x1, y1, x2, y2, _ad = self.active_cue
            cx = (float(x1) + float(x2)) * 0.5
            cy = (float(y1) + float(y2)) * 0.5
            btx, bty = cue_ball
            if self.mapper.H is not None:
                ix, iy = self.mapper.inverse_map_point(btx, bty)
                dist = math.hypot(cx - float(ix), cy - float(iy))
                if dist < self.cue_close_distance_px:
                    cue_is_close = True

        if cue_is_close:
            self.cue_close_frames += 1
        else:
            self.cue_close_frames = 0

        cue_ball_moved = False
        if cue_ball is not None and self.cue_ball_prev_pos is not None:
            move_dist = math.hypot(
                cue_ball[0] - self.cue_ball_prev_pos[0],
                cue_ball[1] - self.cue_ball_prev_pos[1],
            )
            self.cue_ball_motion_accum += move_dist

        if self.frame_id % self.cue_ball_motion_window == 0:
            self.cue_ball_motion_accum *= 0.5

        cue_ball_moved = self.cue_ball_motion_accum > max(
            2.0, self.motion_jitter * 2.0
        )

        if (
            not self.cue_strike_detected
            and not self.soft_strike_detected
            and self.cue_close_frames >= self.cue_close_threshold_frames
            and cue_ball_moved
        ):
            self.soft_strike_detected = True
            self.cue_strike_detected = True
            self.cue_strike_frame = self.frame_id
            self.cue_ball_motion_accum = 0.0
            print(f"[SOFT STRIKE] Cue strike at frame {self.frame_id}")

        if cue_ball is not None:
            self.cue_ball_prev_pos = cue_ball

    def _update_contact_strike_active_cue(self, stabilized_objects: list) -> None:
        """Strike from sustained cue–ball proximity (image px); no motion threshold."""
        cue_ball = None
        for _tid, x, y, label in stabilized_objects:
            if self._is_cueball_label(label):
                cue_ball = (float(x), float(y))
                break

        cue_contact = False
        if self.active_cue is not None and cue_ball is not None and self.mapper.H is not None:
            _ai, x1, y1, x2, y2, _ad = self.active_cue
            btx, bty = cue_ball
            ix, iy = self.mapper.inverse_map_point(btx, bty)
            tix, tiy = float(ix), float(iy)
            px, py = self._box_to_point(
                float(x1), float(y1), float(x2), float(y2), (tix, tiy)
            )
            dist = math.hypot(px - tix, py - tiy)
            if dist < self.cue_contact_distance_px:
                cue_contact = True

        if cue_contact:
            self.cue_contact_frames += 1
        else:
            self.cue_contact_frames = 0

        if (
            not self.cue_strike_detected
            and self.cue_contact_frames >= self.cue_contact_threshold
        ):
            self.cue_strike_detected = True
            self.cue_strike_frame = self.frame_id
            self.cue_contact_frames = 0
            print(f"[CONTACT STRIKE] at frame {self.frame_id}")

    def _prepare_cue_position(
        self, stabilized_objects: list
    ) -> tuple[tuple[float, float] | None, bool]:
        """Label scan; velocity update when detected; capped prediction when missing."""
        had_predicted_prev = self._cue_last_frame_predicted
        self._cue_had_predicted_prev_frame = had_predicted_prev

        raw: tuple[float, float] | None = None
        for _tid, x, y, label in stabilized_objects:
            if self._is_cueball_label(label):
                raw = (float(x), float(y))
                break
        detected = raw is not None
        cue_pos = raw
        if raw is not None:
            self.cue_missing_frames = 0
        else:
            self.cue_missing_frames += 1
            cue_pos = None
            if (
                self.cue_prev_pos is not None
                and self.cue_missing_frames <= self.cue_occlusion_max_predict_frames
            ):
                px, py = self.cue_prev_pos
                vx, vy = self.cue_velocity
                vx *= self.cue_occlusion_velocity_decay
                vy *= self.cue_occlusion_velocity_decay
                self.cue_velocity = (vx, vy)
                if abs(vx) < 20.0 and abs(vy) < 20.0:
                    cue_pos = (px + vx, py + vy)
        if raw is not None and self.cue_prev_pos is not None:
            px, py = self.cue_prev_pos
            dist = math.hypot(raw[0] - px, raw[1] - py)
            if dist > self.prediction_error_threshold and had_predicted_prev:
                self.cue_velocity = (0.0, 0.0)
            else:
                self.cue_velocity = (raw[0] - px, raw[1] - py)

        self._cue_last_frame_predicted = cue_pos is not None and not detected
        return cue_pos, detected

    def _update_cue_strike_spike(
        self,
        cue_pos: tuple[float, float] | None,
        detected: bool,
    ) -> None:
        """Cue ball strike: transition from near-rest to clear motion (table space)."""
        if cue_pos is None:
            return

        x, y = cue_pos
        if self.cue_prev_pos is not None:
            px, py = self.cue_prev_pos
            jump = math.hypot(x - px, y - py)
            if jump > self.cue_mapping_jump_reset_px and detected:
                self.target_trajectory = []
                self.target_ball_id = None
                self.target_locked = False
                self.target_active = False
                self.target_start_pos = None
                self.cue_speed_history = []
                self.cue_near_ball_frames = 0
                self.cue_motion_detected = False
                self.cue_stick_prev_pos = None
                return
            speed = jump
        else:
            speed = 0.0

        self.cue_speed_history.append(speed)
        while len(self.cue_speed_history) > self.cue_speed_history_max:
            self.cue_speed_history.pop(0)

        current = self.cue_speed_history[-1]
        prev_speed = (
            self.cue_speed_history[-2] if len(self.cue_speed_history) >= 2 else 0.0
        )
        prev_prev_speed = (
            self.cue_speed_history[-3] if len(self.cue_speed_history) >= 3 else 0.0
        )
        avg_prev = (prev_speed + prev_prev_speed) / 2.0

        hist = self.cue_speed_history[:-1]
        n = min(16, len(hist))
        baseline = float(median(hist[-n:])) if n else 0.0
        small_thr = max(self.motion_jitter, self.cue_soft_shot_speed_min * 0.5, 0.5)

        if not self.cue_strike_detected:
            adaptive_spike = (
                len(self.cue_speed_history) >= 4
                and current > baseline * 2.0
                and current > small_thr
            )
            legacy_spike = current > 2.0 and (
                (
                    prev_speed < self.cue_rest_speed_max
                    and current > self.cue_min_speed_px
                )
                or (current > avg_prev * 1.8 and current - prev_speed > 1.5)
            )
            if adaptive_spike or legacy_spike:
                self.cue_strike_detected = True
                self.cue_strike_frame = self.frame_id
                print(f"[STRIKE] Cue strike at frame {self.frame_id}")
            elif (
                self.cue_near_ball_frames > 2
                and self.cue_motion_detected
                and self.cue_soft_shot_speed_min < current < 2.0
            ):
                self.cue_strike_detected = True
                self.cue_strike_frame = self.frame_id
                print(
                    f"[STRIKE] Cue strike (soft proximity) at frame {self.frame_id}"
                )

    def _update_cue_trajectory_line(
        self,
        cue_pos: tuple[float, float] | None,
        detected: bool,
    ) -> None:
        """Append real detections only; predicted positions update continuity, not the path."""
        if cue_pos is None:
            return

        if (
            detected
            and self.cue_prev_pos is not None
            and self._cue_had_predicted_prev_frame
            and self.cue_trajectory
        ):
            dist = math.hypot(
                cue_pos[0] - self.cue_prev_pos[0],
                cue_pos[1] - self.cue_prev_pos[1],
            )
            if dist > self.prediction_error_threshold:
                # Predicted points are not in cue_trajectory; snap smoother to last real.
                self.cue_smooth_pos = self.cue_trajectory[-1]

        if self.cue_prev_pos is not None:
            dist = math.hypot(
                cue_pos[0] - self.cue_prev_pos[0],
                cue_pos[1] - self.cue_prev_pos[1],
            )
            if dist > 1.0:
                self.cue_is_moving = True
                self.cue_still_frames = 0
            else:
                self.cue_still_frames += 1
        else:
            self.cue_is_moving = True

        if self.cue_still_frames >= self.cue_still_threshold:
            self.cue_is_moving = False

        if self.cue_is_moving:
            a = self.cue_smooth_alpha
            prev_smooth_before = self.cue_smooth_pos
            if self.cue_smooth_pos is None:
                candidate = cue_pos
            else:
                sx, sy = self.cue_smooth_pos
                cx, cy = cue_pos
                candidate = (
                    a * cx + (1.0 - a) * sx,
                    a * cy + (1.0 - a) * sy,
                )

            last_path = self.cue_trajectory[-1] if self.cue_trajectory else None
            if self._cue_trajectory_point_acceptable(
                candidate[0], candidate[1], last_path
            ):
                self.cue_smooth_pos = candidate
            else:
                if last_path is not None:
                    self.cue_smooth_pos = last_path
                else:
                    self.cue_smooth_pos = prev_smooth_before

            skip_noise = False
            if len(self.cue_trajectory) > 0:
                last = self.cue_trajectory[-1]
                sx, sy = self.cue_smooth_pos
                if (
                    math.hypot(sx - last[0], sy - last[1])
                    < self.cue_trajectory_noise_skip_px
                ):
                    skip_noise = True
            if detected and not skip_noise and self.cue_smooth_pos is not None:
                lp = self.cue_trajectory[-1] if self.cue_trajectory else None
                if self._cue_trajectory_point_acceptable(
                    self.cue_smooth_pos[0], self.cue_smooth_pos[1], lp
                ):
                    self.cue_trajectory.append(self.cue_smooth_pos)
                    if len(self.cue_trajectory) > self.cue_trajectory_max_points:
                        self.cue_trajectory = self.cue_trajectory[
                            -self.cue_trajectory_max_points :
                        ]

        self.cue_prev_pos = cue_pos

    def _draw_cue_trajectory(self, frame) -> None:
        if len(self.cue_trajectory) <= 1 or self.mapper.H is None:
            return
        for i in range(1, len(self.cue_trajectory)):
            x1, y1 = self.cue_trajectory[i - 1]
            x2, y2 = self.cue_trajectory[i]
            pt1 = self.mapper.inverse_map_point(float(x1), float(y1))
            pt2 = self.mapper.inverse_map_point(float(x2), float(y2))
            cv2.line(
                frame,
                (int(pt1[0]), int(pt1[1])),
                (int(pt2[0]), int(pt2[1])),
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )

    def _update_target_ball(
        self, stabilized_objects: list, _prev_snapshot: dict
    ) -> None:
        if not self.shot_active:
            return

        if self.target_ball_id is not None:
            for tid, x, y, label in stabilized_objects:
                if tid == self.target_ball_id and self._is_cueball_label(label):
                    self.target_ball_id = None
                    self.target_locked = False
                    self.target_active = False
                    self.target_trajectory = []
                    self.target_start_pos = None
                    break

        if self.cue_strike_detected and not self.target_locked:
            cue_pos: tuple[float, float] | None = None
            cue_id: int | None = None
            for tid, x, y, label in stabilized_objects:
                if self._is_cueball_label(label):
                    cue_pos = (float(x), float(y))
                    cue_id = tid
                    break

            if cue_pos is not None and cue_id is not None:
                closest_id: int | None = None
                min_dist = float("inf")
                for tid, x, y, label in stabilized_objects:
                    if tid == cue_id:
                        continue
                    if self._is_cueball_label(label):
                        continue
                    d = math.hypot(
                        cue_pos[0] - float(x),
                        cue_pos[1] - float(y),
                    )
                    if d < min_dist:
                        min_dist = d
                        closest_id = tid

                if closest_id is not None and min_dist < self.contact_distance:
                    self.target_ball_id = closest_id
                    self.target_locked = True
                    for tid, x, y, label in stabilized_objects:
                        if tid != closest_id:
                            continue
                        fx, fy = float(x), float(y)
                        self.target_start_pos = (fx, fy)
                        self.target_trajectory = [(fx, fy)]
                        self.target_active = True
                        print(f"[TARGET] Ball {closest_id} selected")
                        break

        if self.target_active and self.target_ball_id is not None:
            tid_target = self.target_ball_id
            for tid, x, y, label in stabilized_objects:
                if tid != tid_target:
                    continue
                if self._is_cueball_label(label):
                    self.target_ball_id = None
                    self.target_locked = False
                    self.target_active = False
                    self.target_trajectory = []
                    self.target_start_pos = None
                    break
                fx, fy = float(x), float(y)
                self.target_trajectory.append((fx, fy))
                break

    def _draw_target_trajectory(self, frame) -> None:
        if self.target_ball_id is None:
            return
        if len(self.target_trajectory) <= 1 or self.mapper.H is None:
            return
        for i in range(1, len(self.target_trajectory)):
            x1, y1 = self.target_trajectory[i - 1]
            x2, y2 = self.target_trajectory[i]
            pt1 = self.mapper.inverse_map_point(float(x1), float(y1))
            pt2 = self.mapper.inverse_map_point(float(x2), float(y2))
            cv2.line(
                frame,
                (int(pt1[0]), int(pt1[1])),
                (int(pt2[0]), int(pt2[1])),
                (0, 0, 255),
                3,
                cv2.LINE_AA,
            )

    def _confirm_pocket(self, track_id: int) -> None:
        if not self._within_shot_window():
            return
        if track_id in self.pocketed_balls:
            return
        self.pocketed_balls.add(track_id)
        self.pocket_candidates.pop(track_id, None)
        pos = self.last_positions.get(track_id)
        if pos is not None:
            self.recently_potted[track_id] = {
                "pos": (float(pos[0]), float(pos[1])),
                "confirmed_frame": self.frame_id,
            }
        self._clear_track_presence_state(track_id)
        self.tracker.remove_track(track_id)
        print(f"[POCKET] Ball {track_id} confirmed at frame {self.frame_id}")

    def _check_pot_undo(self, stabilized_objects: list) -> None:
        if not self.recently_potted:
            return
        expired = [
            tid
            for tid, e in self.recently_potted.items()
            if self.frame_id - e["confirmed_frame"] > self.pot_undo_window_frames
        ]
        for tid in expired:
            self.recently_potted.pop(tid, None)

        for tid, entry in list(self.recently_potted.items()):
            ex, ey = entry["pos"]
            for _obj_id, x, y, _label in stabilized_objects:
                if math.hypot(float(x) - ex, float(y) - ey) <= self.pot_undo_radius_px:
                    self.pocketed_balls.discard(tid)
                    self.recently_potted.pop(tid, None)
                    print(
                        f"[POT UNDO] track_id={tid} reappeared near "
                        f"({ex:.0f},{ey:.0f}) at frame {self.frame_id}"
                    )
                    break

    def _update_pocket_detection(
        self, stabilized_objects: list, current_ids: set
    ) -> None:
        if not self.shot_active or self.mapper.H is None:
            return

        for tid in list(self.pocket_candidates.keys()):
            if tid in self.pocketed_balls:
                del self.pocket_candidates[tid]
                continue
            if tid not in current_ids:
                c = self.pocket_candidates[tid]
                if c.get("confirmed"):
                    self._confirm_pocket(tid)
                else:
                    del self.pocket_candidates[tid]

        for obj_id, x, y, _label in stabilized_objects:
            if obj_id in self.pocketed_balls:
                continue
            if obj_id not in current_ids:
                continue

            tx, ty = float(x), float(y)
            _dist, near_outer, inside_pocket = self._pocket_dist_and_zones(tx, ty)
            if not near_outer:
                if obj_id in self.pocket_candidates:
                    del self.pocket_candidates[obj_id]
                continue

            move = float(self._last_frame_move.get(obj_id, 0.0))

            if obj_id not in self.pocket_candidates:
                self.pocket_candidates[obj_id] = {
                    "frames_in_pocket": 1,
                    "last_seen_frame": self.frame_id,
                    "confirmed": False,
                    "frames_since_candidate": 0,
                    "inside_pocket_frames": 0,
                }
            else:
                c = self.pocket_candidates[obj_id]
                c["frames_in_pocket"] += 1
                c["last_seen_frame"] = self.frame_id

            c = self.pocket_candidates[obj_id]
            if inside_pocket:
                c["inside_pocket_frames"] += 1
            if (
                c["frames_in_pocket"] > self.pocket_candidate_min_frames
                and not c["confirmed"]
            ):
                c["confirmed"] = True
                c["frames_since_candidate"] = 0
            elif c["confirmed"]:
                c["frames_since_candidate"] += 1

            c = self.pocket_candidates[obj_id]
            if not c.get("confirmed"):
                continue
            # Visible confirm: sustained inner zone (avoids brief inner dips without pocket).
            if (
                c["frames_since_candidate"] >= self.pocket_confirm_wait_frames
                and c["frames_in_pocket"] > self.pocket_total_in_zone_frames
                and move < self.pocket_still_speed_px
                and c["inside_pocket_frames"] >= self.pocket_min_inner_frames
            ):
                self._confirm_pocket(obj_id)

    def process_frame(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self._prev_gray is not None:
            diff = cv2.absdiff(gray, self._prev_gray)
            frame_diff = float(cv2.mean(diff)[0])
            if frame_diff > self.scene_change_threshold:
                self.tracker.freeze_frames = 15
                self.cue_trajectory = []
                self.cue_smooth_pos = None
                self.cue_still_frames = 0
                self.cue_velocity = (0.0, 0.0)
                self.cue_is_moving = False
                self.cue_prev_pos = None
                self.cue_missing_frames = 0
                self._cue_last_frame_predicted = False
                self._cue_had_predicted_prev_frame = False
                self.target_trajectory = []
                self.target_ball_id = None
                self.target_locked = False
                self.target_start_pos = None
                self.target_active = False
                self.cue_near_ball_frames = 0
                self.cue_motion_detected = False
                self.cue_stick_prev_pos = None
                self._reset_active_cue_ui()
                self.prev_positions_motion.clear()
                self._frame_median_motions.clear()
                self.missing_frames.clear()
                self.last_positions.clear()
                self.last_seen_moving.clear()
                self.was_active_when_lost.clear()
                self.track_labels.clear()
                self.person_covered_during_loss.clear()
                self._balls_on_table_display = None
                self._balls_on_table_candidate = None
                self._balls_on_table_candidate_frames = 0
                self._rack_cluster_frames = 0
                self._rack_active = False
                self.shot_state = "IDLE"
                self.still_frames = 0
                self.shot_active = False
        self._prev_gray = gray

        self.frame_id += 1

        # Manual-only table initialization: wait for 4 clicks.
        if not self.table_initialized:
            output_frame = frame.copy()
            cv2.putText(
                output_frame,
                f"CLICK 4 TABLE CORNERS ({len(self.click_points)}/4)  - press q to quit",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )
            for i, (px, py) in enumerate(self.click_points):
                cv2.circle(output_frame, (int(px), int(py)), 6, (0, 255, 255), -1)
                cv2.putText(
                    output_frame,
                    str(i + 1),
                    (int(px) + 8, int(py) - 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
            if len(self.click_points) >= 2:
                pts = np.array(self.click_points, dtype=np.int32).reshape((-1, 1, 2))
                cv2.polylines(output_frame, [pts], False, (0, 255, 255), 2)
            return output_frame

        # Once initialized, keep the manual homography/polygon forever.
        self.homography_ready = True

        frame, detections = self.detector.detect(frame, draw_boxes=False)
        self._update_cue_stick_proximity(detections)
        output_frame = frame.copy()

        table_w = self.mapper.DST_W
        table_h = self.mapper.DST_H
        margin = self.table_margin
        bmin = self.detection_box_min
        bmax = self.detection_box_max
        min_conf = float(self.detection_min_confidence)

        mapped_positions: list = []
        filtered_detections: list = []
        cue_detections: list = []
        for det in detections:
            if len(det) == 8:
                x1, y1, x2, y2 = int(det[0]), int(det[1]), int(det[2]), int(det[3])
                cx, cy = int(det[4]), int(det[5])
                label = str(det[6])
                conf = float(det[7])
            else:
                x1, y1, x2, y2 = int(det[0]), int(det[1]), int(det[2]), int(det[3])
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2
                label = str(det[4])
                conf = float(det[5])

            if self._is_cue_stick_label(label):
                cue_detections.append(
                    (float(x1), float(y1), float(x2), float(y2), conf, "cue_stick")
                )
                continue

            if conf < min_conf:
                continue

            box_w = x2 - x1
            box_h = y2 - y1
            if box_w < bmin or box_h < bmin or box_w > bmax or box_h > bmax:
                continue

            mx, my = self.mapper.map_point(float(cx), float(cy))
            if self.mapper.H is not None:
                if not (
                    margin <= mx <= table_w - margin
                    and margin <= my <= table_h - margin
                ):
                    continue

            filtered_detections.append(det)
            mapped_positions.append((mx, my))

        self._update_dynamic_scale_from_detections(filtered_detections)

        tracked_objects = self.tracker.update(
            frame,
            filtered_detections,
            self.frame_id,
            mapped_positions=mapped_positions if filtered_detections else None,
        )
        stabilized_objects = self.id_stabilizer.update(tracked_objects)

        self._update_active_cue_stability(cue_detections, stabilized_objects)
        if self.draw_cue_stick_debug and self.active_cue is not None:
            _ai, ax1, ay1, ax2, ay2, _ad = self.active_cue
            cv2.rectangle(
                output_frame,
                (int(ax1), int(ay1)),
                (int(ax2), int(ay2)),
                (0, 255, 0),
                3,
            )

        current_ids = {obj_id for obj_id, _, _, _ in stabilized_objects}

        self._update_occlusion_counters(stabilized_objects, current_ids)
        self._check_pot_undo(stabilized_objects)

        # Visible tracks only (missing / potted excluded from shot motion)
        active_set = set(current_ids)

        # Snapshot before we overwrite prev_positions (target ball motion vs last frame)
        prev_positions_snapshot = dict(self.prev_positions)

        self._last_frame_move.clear()

        self._update_robust_shot_detection(stabilized_objects, active_set)

        moving_ids: set = set()
        move_thr = float(self.motion_threshold_adaptive)

        for obj_id, x, y, label in stabilized_objects:
            if obj_id not in active_set:
                continue

            prev = self.prev_positions.get(obj_id)
            vx, vy = 0.0, 0.0
            if prev is not None:
                rel = self._last_rel_motion_by_id.get(obj_id)
                if rel is not None:
                    dist = rel
                else:
                    dx = x - prev[0]
                    dy = y - prev[1]
                    dist = sqrt(dx * dx + dy * dy)
                vx, vy = float(x - prev[0]), float(y - prev[1])

                if dist > move_thr:
                    moving_ids.add(obj_id)

                self._last_frame_move[obj_id] = dist
            else:
                moving_ids.add(obj_id)
                self._last_frame_move[obj_id] = 0.0

            self.prev_positions[obj_id] = (x, y)
            self.prev_velocities[obj_id] = (vx, vy)

        for tid in current_ids:
            self.last_seen_moving[tid] = tid in moving_ids

        for track_id in list(self.missing_frames.keys()):
            if track_id in current_ids:
                continue
            self._prune_stale_occlusion_if_far(track_id)
            if track_id not in self.missing_frames:
                continue
            if not self._eligible_potted_by_occlusion(track_id):
                continue
            self._confirm_pocket(track_id)

        self._update_pocket_detection(stabilized_objects, current_ids)
        self._update_rack_detection(stabilized_objects)

        cue_pos, cue_detected = self._prepare_cue_position(stabilized_objects)
        self._update_cue_strike_spike(cue_pos, cue_detected)
        self._update_cue_trajectory_line(cue_pos, cue_detected)
        self._draw_cue_trajectory(output_frame)

        self._update_soft_strike_active_cue(stabilized_objects)

        self._update_contact_strike_active_cue(stabilized_objects)

        self._update_target_ball(stabilized_objects, prev_positions_snapshot)

        self._draw_detection_boxes(
            output_frame,
            filtered_detections,
            shot_active=self.shot_active,
            moving_ids=moving_ids,
            stabilized_objects=stabilized_objects,
        )

        if self.frame_id % 5 == 0:
            rows = [
                [self.frame_id, track_id, x_center, y_center, label]
                for track_id, x_center, y_center, label in stabilized_objects
            ]
            if rows:
                self._csv_writer.writerows(rows)

        for track_id, x_center, y_center, label in stabilized_objects:
            if self.shot_active and track_id not in moving_ids:
                continue
            if self.draw_track_text_only_when_moving and track_id not in moving_ids:
                continue
            if self.mapper.H is not None:
                ix, iy = self.mapper.inverse_map_point(x_center, y_center)
            else:
                ix, iy = x_center, y_center
            if self.shot_active and track_id in moving_ids:
                if self._is_cueball_label(label):
                    text_color = (255, 255, 255)
                    text = f"CUE {track_id}"
                else:
                    text_color = (0, 255, 0)
                    text = f"{track_id}"
            elif self._is_cueball_label(label):
                text_color = (255, 255, 255)
                text = f"CUE {track_id}"
            else:
                text_color = (0, 255, 255)
                text = f"{track_id}"
            cv2.putText(
                output_frame,
                text,
                (int(ix), max(0, int(iy) - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                text_color,
                2,
            cv2.LINE_AA,
        )

        self._draw_target_trajectory(output_frame)

        if (
            self.cue_strike_detected
            and self.cue_strike_frame is not None
            and (self.frame_id - self.cue_strike_frame) < self.cue_strike_duration
        ):
            cv2.putText(
                output_frame,
                "CUE STRIKE",
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 255, 255),
                3,
                cv2.LINE_AA,
            )

        cv2.putText(
            output_frame,
            f"SHOT: {self.shot_state}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0) if self.shot_state == "ACTIVE" else (0, 0, 255),
            2,
            cv2.LINE_AA,
        )

        if self.table_polygon_np is not None and self.table_polygon_np.size >= 6:
            poly_draw = self.table_polygon_np.reshape((-1, 1, 2))
            cv2.polylines(
                output_frame,
                [poly_draw],
                isClosed=True,
                color=(0, 255, 0),
                thickness=2,
            )

        # self._draw_pocket_debug_radii(output_frame)

        if self.show_warped_debug and self.mapper.H is not None:
            cv2.imshow("warped_table", self.mapper.warp_frame(frame))

        h, w = output_frame.shape[:2]
        balls_on_table = self._stable_balls_on_table(stabilized_objects)
        potted_total = len(self.pocketed_balls)
        debug_text = f"Balls on table: {balls_on_table}   Potted: {potted_total}"
        (tw, th), _ = cv2.getTextSize(debug_text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        cv2.rectangle(
            output_frame,
            (w - tw - 30, 10),
            (w - 10, 10 + th + 20),
            (0, 0, 0),
            -1,
        )
        cv2.putText(
            output_frame,
            debug_text,
            (w - tw - 20, 10 + th + 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )

        return output_frame

    def __del__(self):
        csv_file = getattr(self, "_csv_file", None)
        if csv_file and not csv_file.closed:
            csv_file.close()
