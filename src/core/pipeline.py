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
    def __init__(self):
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

        # Active cue stick (separate YOLO model): stability + cooldown, single overlay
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
        self.missing_tracks: dict = {}
        self.missing_threshold = 8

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
        self.motion_history: list = []
        self.motion_window = 5
        self.shot_active = False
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

        self.table_margin = 20
        self.detection_box_min = 8
        self.detection_box_max = 60
        self.detection_min_confidence = 0.5

        # Cue ball strike (start-from-rest, table space) + yellow trajectory (visual)
        self.cue_speed_history: list[float] = []
        self.cue_prev_pos: tuple[float, float] | None = None
        self.cue_velocity = (0.0, 0.0)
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
        self.pocket_ui_events: list[dict] = []
        self.pocket_ui_duration = 30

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
        """Shot start/end from flow-compensated motion; adaptive threshold from noise median."""
        rels, self._camera_pan_active = self._compute_relative_motions(
            stabilized_objects, active_set, self.prev_positions_motion
        )
        self._last_rel_motion_by_id = {tid: d for tid, d in rels}

        motions = [d for _tid, d in rels]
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

        real_motion_detected = any(
            d > self.motion_threshold_adaptive for d in motions
        )

        self.motion_history.append(real_motion_detected)
        if len(self.motion_history) > self.motion_window:
            self.motion_history.pop(0)

        moving_count = sum(self.motion_history)
        still_count = len(self.motion_history) - moving_count

        if not self.shot_active and moving_count >= 2:
            self.shot_active = True
            self.cue_trajectory = []
            self.cue_smooth_pos = None
            self.cue_still_frames = 0
            self.cue_velocity = (0.0, 0.0)
            self.cue_is_moving = False
            self.cue_speed_history = []
            self.cue_prev_pos = None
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
            self.motion_history = []
            print("[SHOT START]")

        if self.shot_active and still_count >= 4:
            self.shot_active = False
            self.pocket_candidates.clear()
            print("[SHOT END]")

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
    def _is_cue_label(label: str) -> bool:
        n = label.lower().replace(" ", "").replace("-", "_")
        if "cue" in n:
            return True
        return n in ("white", "whiteball", "white_ball")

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
                elif Pipeline._is_cue_label(lbl):
                    color = (255, 255, 255)
                else:
                    color = (0, 255, 0)
            else:
                is_cue = Pipeline._is_cue_label(det_label)
                color = (255, 255, 255) if is_cue else (0, 255, 0)

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1)

    def _find_cue_table_pos(self, stabilized_objects: list) -> tuple[float, float, str] | None:
        for _tid, x, y, lab in stabilized_objects:
            if self._is_cue_label(lab):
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
            if self._is_cue_label(label):
                return _cx, _cy
        return None

    def _estimate_cue_stick_image_pos(
        self, detections: list, ball_cx: float, ball_cy: float
    ) -> tuple[float, float] | None:
        """YOLO class name 'stick' / 'cue_tip' / long-thin box near cue ball (image px)."""
        best_label: tuple[float, float] | None = None
        best_d = float("inf")
        for det in detections:
            if len(det) < 6:
                continue
            x1, y1, x2, y2 = float(det[0]), float(det[1]), float(det[2]), float(det[3])
            _cx, _cy, label = self._detection_center_and_label(det)
            lab = label.lower().replace(" ", "").replace("-", "_")
            if self._is_cue_label(label):
                continue
            if "stick" in lab or "cuetip" in lab or lab == "tip":
                px, py = self._box_to_point(x1, y1, x2, y2, (ball_cx, ball_cy))
                d = math.hypot(px - ball_cx, py - ball_cy)
                if d < best_d:
                    best_d = d
                    best_label = (px, py)
        if best_label is not None:
            return best_label

        best_h: tuple[float, float] | None = None
        best_dh = float("inf")
        for det in detections:
            if len(det) < 6:
                continue
            x1, y1, x2, y2 = float(det[0]), float(det[1]), float(det[2]), float(det[3])
            _cx, _cy, label = self._detection_center_and_label(det)
            if self._is_cue_label(label):
                continue
            w, h = max(1, int(x2 - x1)), max(1, int(y2 - y1))
            ar = max(w, h) / min(w, h)
            if ar < self.cue_stick_aspect_ratio_min:
                continue
            px, py = self._box_to_point(x1, y1, x2, y2, (ball_cx, ball_cy))
            d = math.hypot(px - ball_cx, py - ball_cy)
            if d > 220.0:
                continue
            if d < best_dh:
                best_dh = d
                best_h = (px, py)
        return best_h

    def _update_cue_stick_proximity(self, detections: list) -> None:
        ball = self._find_cue_ball_image_center(detections)
        if ball is None:
            self.cue_near_ball_frames = 0
            self.cue_motion_detected = False
            self.cue_stick_prev_pos = None
            return

        bx, by = ball
        stick = self._estimate_cue_stick_image_pos(detections, bx, by)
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
            if self._is_cue_label(label):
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
            if self._is_cue_label(label):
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
            if self._is_cue_label(label):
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
            if self._is_cue_label(label):
                raw = (float(x), float(y))
                break
        detected = raw is not None
        cue_pos = raw
        if cue_pos is None and self.cue_prev_pos is not None:
            px, py = self.cue_prev_pos
            vx, vy = self.cue_velocity
            predicted = (px + vx, py + vy)
            if abs(vx) < 20.0 and abs(vy) < 20.0:
                cue_pos = predicted
            else:
                cue_pos = self.cue_prev_pos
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
        """Append while cue_is_moving; drop bad predicted point when detection returns."""
        if cue_pos is None:
            return

        if (
            detected
            and self.cue_prev_pos is not None
            and self._cue_had_predicted_prev_frame
        ):
            dist = math.hypot(
                cue_pos[0] - self.cue_prev_pos[0],
                cue_pos[1] - self.cue_prev_pos[1],
            )
            if dist > self.prediction_error_threshold and self.cue_trajectory:
                self.cue_trajectory.pop()
                self.cue_smooth_pos = (
                    self.cue_trajectory[-1] if self.cue_trajectory else None
                )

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
            if self.cue_smooth_pos is None:
                self.cue_smooth_pos = cue_pos
            else:
                sx, sy = self.cue_smooth_pos
                cx, cy = cue_pos
                self.cue_smooth_pos = (
                    a * cx + (1.0 - a) * sx,
                    a * cy + (1.0 - a) * sy,
                )

            skip_noise = False
            if len(self.cue_trajectory) > 0:
                last = self.cue_trajectory[-1]
                sx, sy = self.cue_smooth_pos
                if (
                    math.hypot(sx - last[0], sy - last[1])
                    < self.cue_trajectory_noise_skip_px
                ):
                    skip_noise = True
            if not skip_noise:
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
                if tid == self.target_ball_id and self._is_cue_label(label):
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
                if self._is_cue_label(label):
                    cue_pos = (float(x), float(y))
                    cue_id = tid
                    break

            if cue_pos is not None and cue_id is not None:
                closest_id: int | None = None
                min_dist = float("inf")
                for tid, x, y, label in stabilized_objects:
                    if tid == cue_id:
                        continue
                    if self._is_cue_label(label):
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
                if self._is_cue_label(label):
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
        if track_id in self.pocketed_balls:
            return
        self.pocketed_balls.add(track_id)
        self.pocket_candidates.pop(track_id, None)
        self.prev_positions.pop(track_id, None)
        self.prev_velocities.pop(track_id, None)
        self.missing_tracks.pop(track_id, None)
        self.tracker.remove_track(track_id)
        print(f"[POCKET] Ball {track_id} confirmed at frame {self.frame_id}")
        self.pocket_ui_events.append(
            {
                "id": track_id,
                "expires_at": self.frame_id + self.pocket_ui_duration,
            }
        )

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
                }
            else:
                c = self.pocket_candidates[obj_id]
                c["frames_in_pocket"] += 1
                c["last_seen_frame"] = self.frame_id

            c = self.pocket_candidates[obj_id]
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
                self.motion_history.clear()
                self._frame_median_motions.clear()
        self._prev_gray = gray

        self.frame_id += 1

        # TEMP DEBUG: disable expiration so events stay for debugging
        # self.pocket_ui_events = [
        #     e
        #     for e in self.pocket_ui_events
        #     if self.frame_id < e.get("expires_at", 0)
        # ]

        if not self.homography_ready:
            success = self.mapper.compute_homography(frame)
            if not success:
                self.mapper.set_manual_corners(
                    np.float32(
                        [
                            [100, 200],
                            [1800, 200],
                            [1800, 900],
                            [100, 900],
                        ]
                    )
                )
            self.homography_ready = True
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
            self.motion_history.clear()
            self._frame_median_motions.clear()

        frame, detections = self.detector.detect(frame, draw_boxes=False)
        self._update_cue_stick_proximity(detections)
        output_frame = frame.copy()

        cue_detections = self.detector.detect_cue(frame)

        table_w = self.mapper.DST_W
        table_h = self.mapper.DST_H
        margin = self.table_margin
        bmin = self.detection_box_min
        bmax = self.detection_box_max
        min_conf = float(self.detection_min_confidence)

        mapped_positions: list = []
        filtered_detections: list = []
        for det in detections:
            if len(det) == 8:
                x1, y1, x2, y2 = int(det[0]), int(det[1]), int(det[2]), int(det[3])
                cx, cy = int(det[4]), int(det[5])
                conf = float(det[7])
            else:
                x1, y1, x2, y2 = int(det[0]), int(det[1]), int(det[2]), int(det[3])
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2
                conf = float(det[5])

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

        for track_id in list(self.prev_positions.keys()):
            if track_id not in current_ids:
                self.missing_tracks[track_id] = self.missing_tracks.get(track_id, 0) + 1

        for tid in current_ids:
            self.missing_tracks[tid] = 0

        for track_id, miss_count in list(self.missing_tracks.items()):
            if miss_count > self.missing_threshold:
                print(f"[POTTED] track_id={track_id}")
                self.prev_positions.pop(track_id, None)
                self.prev_velocities.pop(track_id, None)
                del self.missing_tracks[track_id]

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

        self._update_pocket_detection(stabilized_objects, current_ids)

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
                if self._is_cue_label(label):
                    text_color = (255, 255, 255)
                    text = f"CUE {track_id}"
                else:
                    text_color = (0, 255, 0)
                    text = f"{track_id}"
            elif self._is_cue_label(label):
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
            f"SHOT: {'ACTIVE' if self.shot_active else 'IDLE'}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0) if self.shot_active else (0, 0, 255),
            2,
            cv2.LINE_AA,
        )

        # self._draw_pocket_debug_radii(output_frame)

        if self.show_warped_debug and self.mapper.H is not None:
            cv2.imshow("warped_table", self.mapper.warp_frame(frame))

        if self.debug_ui:
            print(f"[UI DEBUG] events={self.pocket_ui_events}")
        for i, event in enumerate(self.pocket_ui_events):
            text = f"BALL POTTED (ID: {event['id']})"
            y = 100 + i * 30
            print(f"[UI DRAW] {text} at frame {self.frame_id}")
            cv2.rectangle(
                output_frame, (10, y - 30), (500, y + 10), (0, 0, 0), -1
            )
            cv2.putText(
                output_frame,
                text,
                (20, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 255, 255),
                3,
                cv2.LINE_AA,
            )

        return output_frame

    def __del__(self):
        csv_file = getattr(self, "_csv_file", None)
        if csv_file and not csv_file.closed:
            csv_file.close()
