"""
Per-frame processing: YOLO -> table mapping -> tracking -> shot / strike / pocket logic -> overlay.

All game logic runs in table space (1000x500, see TableMapper); only drawing goes back to image pixels.
"""
import csv
import os

import cv2
import numpy as np

from detection.yolo_detector import YOLODetector
from game import overlay
from game.cloth import ClothCheck
from game.count import BallCount
from game.identity import BallIdentity
from game.cue import CuePath, CueStick, StrikeDetector
from game.labels import is_cue_stick, is_cueball
from game.motion import BallMotion
from game.pots import PotDetector, nearest_pocket
from game.rack import RackDetector
from game.scale import TableScale
from game.shot import ShotStateMachine
from game.target import TargetTracker
from preprocessing.table_mapper import TableMapper
from tracking.ball_tracker import BallTracker


class Pipeline:
    def __init__(self, fps: float = 30.0, model_path=None, log_path: str = os.path.join("outputs", "logs", "detections.csv"),
                 view: str = "end"):
        """view: "end" = camera behind a short rail (long rails go into the image), "side" = broadcast side view."""
        if view not in ("end", "side"):
            raise ValueError("view must be 'end' or 'side'")
        self.fps = float(fps) if fps and fps > 1e-6 else 30.0
        self.view = view
        self.mapper = TableMapper()
        self.detector = YOLODetector(model_path) if model_path else YOLODetector()
        self.tracker = BallTracker()
        self.frame_id = 0

        # CSV log: every 5th processed frame, tracked (id, x, y, label) in table space.
        os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
        self._csv_file = open(log_path, "a", newline="", encoding="utf-8")
        self._csv_writer = csv.writer(self._csv_file)
        if self._csv_file.tell() == 0:
            self._csv_writer.writerow(["frame_id", "ball_id", "x", "y", "label"])

        # Display options
        self.show_warped_debug = False
        self.draw_cue_stick_debug = True
        self.draw = True  # False: no overlay is drawn (headless recording), process_frame returns the frame as is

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

        # Zoom-dependent thresholds, recomputed each frame from mean ball size (table px)
        self.scale = TableScale()

        # Shot state machine (IDLE / ACTIVE) on camera-compensated ball motion
        self.shot = ShotStateMachine(self.fps)

        # Per-ball motion, pots (occlusion + pocket zones), new rack
        self.motion = BallMotion()
        self.pots = PotDetector(self.fps, self.motion, self.scale)
        self.rack = RackDetector()

        # Cue stick (image px), strike detection and cue ball path (table px)
        self.stick = CueStick()
        self.strike = StrikeDetector()
        self.cue_path = CuePath(self.mapper, self._inside_table_image)

        # Target ball (red line): closest object ball to the cue ball at strike time
        self.target = TargetTracker()

        # Bare-cloth check: keeps balls hidden behind a player on the ball count
        self.cloth = ClothCheck()
        # 10-ball: on table (cue included) + potted = 11; recounts fix missed / false pots
        self.count = BallCount(total=11)
        # Which ball is which, by color (learned once the balls are apart); its count feeds the recount
        self.identity = BallIdentity()

    # ------------------------------------------------------------------ resets

    def _on_scene_cut(self) -> None:
        self.tracker.freeze_frames = 15
        self.cue_path.reset()
        self.target.reset()
        self.stick.reset_proximity()
        self.stick.reset_active()
        self.shot.reset()
        self.pots.reset_occlusion()
        self.rack.reset()

    def _on_shot_start(self) -> None:
        self.cue_path.reset()
        self.strike.reset()
        self.target.reset()
        self.stick.reset_proximity()
        self.stick.reset_active()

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
        self.mapper.set_manual_corners(pts, end_view=self.view == "end")
        self.table_polygon_np = pts.astype(np.int32)
        self.table_initialized = True
        print("✅ Table initialized and locked")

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
            return overlay.draw_setup_prompt(frame, self.click_points)

        if not self.cloth.ready:
            self.cloth.learn(frame, self.table_polygon_np)
        detections = self.detector.detect(frame)
        self.stick.update_proximity(detections)
        output = frame.copy() if self.draw else frame

        balls, positions, cue_sticks = self._split_detections(detections)
        self.scale.update(balls, self.mapper)

        objects = self.tracker.update(frame, balls, self.frame_id, positions)
        current_ids = {tid for tid, _, _, _ in objects}
        cue_ball = next(((float(x), float(y)) for _, x, y, lab in objects if is_cueball(lab)), None)

        self.stick.update_active(cue_sticks, cue_ball, self.mapper)
        if self.draw and self.draw_cue_stick_debug and self.stick.active is not None:
            overlay.draw_active_cue(output, self.stick.active)

        self.pots.update_presence(objects, current_ids, self.shot.active, self.scale)
        self.pots.check_undo(objects, self.frame_id)
        self.motion.clear_frame()
        shot_event = self.shot.update(objects, self.scale, self.frame_id)
        if shot_event == "start":
            self._on_shot_start()
        elif shot_event == "end":
            self.pots.drop_far_candidates(objects, self.scale)
        moving_ids = self.motion.update(objects, current_ids, self.shot.rel_motion_by_id, self.shot.motion_threshold)

        def spot_is_bare(tx: float, ty: float) -> bool:
            return self.cloth.is_bare(frame, self.mapper, tx, ty, self.scale.ball_radius_table_px)

        potted = self.pots.update_pots(objects, current_ids, shot_active=self.shot.active,
                                       in_shot_window=self.shot.in_window(self.frame_id), scale=self.scale,
                                       frame_id=self.frame_id, spot_is_bare=spot_is_bare)
        for tid in potted:
            self.tracker.remove_track(tid)  # potted ids are never reused
            pot_pos = self.pots.recently_potted.get(tid, {}).get("pos")
            if pot_pos is not None:
                self.identity.mark_potted(pot_pos, self.frame_id, max_px=self.scale.ball_radius_table_px * 6.0)
        if self.rack.update(objects, self.motion.last_frame_move, self.scale, self.frame_id):
            self.pots.new_rack()
            self.count.new_rack()
            self.identity.reset()
        observed = self.pots.count_balls_on_table(objects, spot_is_bare, self.scale)
        self.identity.update(frame, balls, positions, self.frame_id, settled=not self.shot.active,
                             same_spot_px=self.scale.ball_radius_table_px * 2.0)
        if not self.identity.ready:
            # Learn when still, every tracked ball detected this frame and none hidden
            self.identity.try_learn(frame, balls, positions, frame_id=self.frame_id,
                                    ok=not self.shot.active and len(balls) == len(objects) == observed)
        if self.identity.ready:
            pocket_mouth = self.scale.pocket_radius * self.pots.count_pocket_exclusion
            observed = self.identity.count_on_table(self.frame_id, spot_is_bare,
                                                    lambda tx, ty: nearest_pocket(tx, ty)[0] < pocket_mouth)
        self.count.update(observed, len(self.pots.potted), settled=not self.shot.active, frame_id=self.frame_id,
                          by_identity=self.identity.lost_a_known_ball)

        # Spike check reads the path's previous position, so it runs before the path update.
        cue_pos, cue_detected = self.cue_path.prepare(cue_ball, self.scale)
        if self.strike.update_spike(cue_pos, cue_detected, self.cue_path.prev_pos, self.stick, self.scale, self.frame_id):
            self.target.reset()
            self.stick.reset_proximity()
        self.cue_path.update(cue_pos, cue_detected, self.scale)
        if self.draw:
            overlay.draw_path(output, self.mapper, self.cue_path.trajectory, overlay.YELLOW, 2)
        self.strike.update_soft(cue_ball, self.stick.active, self.mapper, self.scale, self.frame_id)
        self.strike.update_contact(cue_ball, self.stick.active, self.mapper, self.scale, self.frame_id)
        self.target.update(objects, shot_active=self.shot.active, strike_detected=self.strike.detected,
                           contact_distance=self.scale.contact_distance)

        if self.frame_id % 5 == 0 and objects:
            self._csv_writer.writerows([[self.frame_id, tid, x, y, lab] for tid, x, y, lab in objects])

        if not self.draw:
            return output
        overlay.draw_overlay(
            output, self.mapper, objects, moving_ids,
            ball_radius=self.scale.ball_radius_table_px,
            shot_active=self.shot.active,
            shot_state=self.shot.state,
            target_path=self.target.path,
            show_strike=self.strike.visible(self.frame_id),
            table_polygon=self.table_polygon_np,
            balls_on_table=self.count.on_table(len(self.pots.potted)),
            potted=self.count.potted(len(self.pots.potted)),
            seen=self.count.seen,
            mismatch=self.count.mismatch,
            swatches=self.identity.swatches(),
        )
        if self.show_warped_debug:
            cv2.imshow("warped_table", self.mapper.warp_frame(frame))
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
