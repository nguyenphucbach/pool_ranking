from __future__ import annotations

from collections import Counter, deque
from math import sqrt
from typing import Dict, List, Optional, Tuple, Union

import cv2
import numpy as np

TrackedObject = Tuple[int, int, int, str]
Detection6 = Tuple[int, int, int, int, str, float]
Detection8 = Tuple[int, int, int, int, int, int, str, float]
Detection = Union[Detection6, Detection8]

COLOR_HIST_BINS = 16


def _uniform_color_hist() -> np.ndarray:
    return np.full(COLOR_HIST_BINS, 1.0 / COLOR_HIST_BINS, dtype=np.float32)


def extract_color_feature(
    frame: np.ndarray, x1: int, y1: int, x2: int, y2: int
) -> np.ndarray:
    """Crop ROI, HSV, 16-bin normalized hue histogram (L1 sum = 1)."""
    h_img, w_img = frame.shape[:2]
    x1c = max(0, min(int(x1), w_img - 1))
    x2c = max(0, min(int(x2), w_img))
    y1c = max(0, min(int(y1), h_img - 1))
    y2c = max(0, min(int(y2), h_img))
    if x2c <= x1c or y2c <= y1c:
        return _uniform_color_hist()

    roi = frame[y1c:y2c, x1c:x2c]
    if roi.size == 0:
        return _uniform_color_hist()

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0], None, [COLOR_HIST_BINS], [0, 180])
    cv2.normalize(hist, hist, alpha=1.0, beta=0.0, norm_type=cv2.NORM_L1)
    out = hist.flatten().astype(np.float32)
    s = float(out.sum())
    if s < 1e-12:
        return _uniform_color_hist()
    out /= s
    return out


class BallTracker:
    """
    Greedy match uses position, normalized color, motion consistency (predicted vs det),
    and confidence; color re-ID + temporal history for hard cases.
    """

    def __init__(
        self,
        max_distance: float = 50.0,
        max_missed: int = 5,
        # Bhattacharyya distance on H-histograms ∈ [0, 1]; lower = more similar.
        color_similarity_threshold: float = 0.30,
        color_ema_alpha: float = 0.35,
        confidence_scale: float = 10.0,
        adaptive_distance_cutoff: float = 50.0,
        reid_color_threshold: float = 0.20,
        max_history: int = 60,
        history_reid_max_diff: float = 0.40,
        w_motion: float = 1.0,
        motion_static_threshold: float = 3.0,
        static_speed_threshold: float = 2.0,
        static_lock_frames: int = 5,
        label_history_len: int = 10,
        anchor_ema_alpha: float = 0.1,
        w_anchor_static: float = 0.45,
        w_anchor_moving: float = 0.06,
        identity_lock_displacement_px: float = 2.0,
        identity_lock_frames: int = 10,
        debug: bool = False,
    ) -> None:
        self.max_distance = float(max_distance)
        self.max_missed = int(max_missed)
        # If Bhattacharyya distance is below this, treat as "strong color match" (gate OR branch).
        self.color_similarity_threshold = float(color_similarity_threshold)
        self.confidence_scale = float(confidence_scale)
        # Below this track–detection distance: w_d=1, w_c=25; else w_d=0.5, w_c=35 (scene-cut friendly).
        self.adaptive_distance_cutoff = float(adaptive_distance_cutoff)
        # After greedy matching: re-link unmatched dets to unmatched tracks by color only (scene cuts).
        self.reid_color_threshold = float(reid_color_threshold)
        # Temporal memory: re-ID after scene cuts (frames since last_seen <= max_history).
        self.max_history = int(max_history)
        # Best history match accepted if color_diff < this (after global greedy by lowest diff).
        self.history_reid_max_diff = float(history_reid_max_diff)
        self.w_motion = float(w_motion)
        self.motion_static_threshold = float(motion_static_threshold)
        self.static_speed_threshold = float(static_speed_threshold)
        self.static_lock_frames = int(static_lock_frames)
        self.label_history_len = int(label_history_len)
        self.color_ema_alpha = float(color_ema_alpha)
        self.debug = bool(debug)
        self.next_id = 1
        self.freeze_frames = 0

        # id -> {"position": (x, y) in table space if transformer set, else image space}
        self.tracks: Dict[int, Dict[str, object]] = {}
        # track_id -> last known appearance for revival when track slot was dropped
        self.track_history: Dict[int, Dict[str, object]] = {}
        # track_id -> snapshot when active track exceeded max_missed (for ReID after scene cuts)
        self.lost_tracks: Dict[int, Dict[str, object]] = {}
        self.lost_track_ttl_frames: int = 60
        self.lost_reid_max_distance: float = 120.0
        self.lost_reid_max_color_diff: float = 0.40
        # Slow EMA of mapped position when nearly static: anchor = (1-a)*old + a*new
        self.anchor_ema_alpha = float(anchor_ema_alpha)
        self.w_anchor_static = float(w_anchor_static)
        self.w_anchor_moving = float(w_anchor_moving)
        self.identity_lock_displacement_px = float(identity_lock_displacement_px)
        self.identity_lock_frames = int(identity_lock_frames)
        self.anchor_positions: Dict[int, Tuple[float, float]] = {}

    def remove_track(self, track_id: int) -> None:
        """Remove a track immediately (e.g. pocket confirmed). Does not reuse the id."""
        self.tracks.pop(track_id, None)
        self.anchor_positions.pop(track_id, None)
        self.track_history.pop(track_id, None)
        self.lost_tracks.pop(track_id, None)

    def update(
        self,
        frame: np.ndarray,
        detections: List[Detection],
        frame_id: int = 0,
        mapped_positions: Optional[List[Tuple[int, int]]] = None,
    ) -> List[TrackedObject]:
        self._prune_lost_tracks(frame_id)

        image_centers = [self._center_from_box(d) for d in detections]
        if (
            mapped_positions is not None
            and len(mapped_positions) == len(detections)
            and len(detections) > 0
        ):
            positions = list(mapped_positions)
        else:
            positions = self._tracking_positions(image_centers)
        labels = [self._label_from_detection(d) for d in detections]
        bboxes = [self._bbox_from_detection(d) for d in detections]
        colors = [
            extract_color_feature(frame, bx[0], bx[1], bx[2], bx[3]) for bx in bboxes
        ]
        confidences = [self._confidence_from_detection(d) for d in detections]

        for track_data in self.tracks.values():
            if "velocity" not in track_data:
                p = track_data["position"]  # type: ignore[index]
                track_data["previous_position"] = (int(p[0]), int(p[1]))
                track_data["velocity"] = (0.0, 0.0)
            if "label_history" not in track_data:
                track_data["label_history"] = deque(maxlen=self.label_history_len)
                track_data["label_history"].append(str(track_data["label"]))
            if "static_frames" not in track_data:
                track_data["static_frames"] = 0
            if "locked" not in track_data:
                track_data["locked"] = False
            if "identity_locked" not in track_data:
                track_data["identity_locked"] = False
            if "micro_move_frames" not in track_data:
                track_data["micro_move_frames"] = 0

        frozen = self.freeze_frames > 0
        if self.freeze_frames > 0:
            self.freeze_frames -= 1

        unmatched_tracks = set(self.tracks.keys())
        unmatched_detections = set(range(len(positions)))
        assignments: List[Tuple[int, int]] = []

        # Identity-locked tracks: nearest-det only (no greedy / no color re-ID swap).
        locked_assignments = self._match_identity_locked_tracks(
            unmatched_tracks, unmatched_detections, positions
        )
        for track_id, det_idx in locked_assignments:
            self._apply_detection_to_track(track_id, det_idx, positions, colors, labels)
            unmatched_tracks.discard(track_id)
            unmatched_detections.discard(det_idx)

        # (total_score, track_id, det_idx, match_kind) — lower is better
        candidates: List[Tuple[float, int, int, str]] = []
        for track_id, track_data in self.tracks.items():
            if track_id not in unmatched_tracks:
                continue
            if track_data.get("identity_locked", False):
                continue
            tx, ty = track_data["position"]  # type: ignore[index]
            track_hist = self._as_color_hist(track_data["color_feature"])
            vx, vy = track_data["velocity"]  # type: ignore[index]
            ppx, ppy = track_data["previous_position"]  # type: ignore[index]
            is_moving = (
                self._distance((int(ppx), int(ppy)), (tx, ty))
                > self.motion_static_threshold
            )
            for det_idx, (px, py) in enumerate(positions):
                if det_idx not in unmatched_detections:
                    continue
                dist = self._distance((tx, ty), (px, py))
                pred_x = float(tx) + float(vx)
                pred_y = float(ty) + float(vy)
                motion_diff = sqrt(
                    (pred_x - float(px)) ** 2 + (pred_y - float(py)) ** 2
                )
                det_hist = np.asarray(colors[det_idx], dtype=np.float64).reshape(-1)
                color_diff = self._bhattacharyya_distance(track_hist, det_hist)

                # Gate: allow match if close in space OR strong color agreement
                if dist > self.max_distance and color_diff > self.color_similarity_threshold:
                    continue

                if dist < self.adaptive_distance_cutoff:
                    w_d, w_c = 1.0, 25.0
                else:
                    w_d, w_c = 0.5, 35.0
                if is_moving:
                    w_c_eff, w_m_eff = w_c * 0.9, self.w_motion * 1.4
                    w_anchor_eff = self.w_anchor_moving
                else:
                    w_c_eff, w_m_eff = w_c * 1.1, self.w_motion * 0.55
                    w_anchor_eff = self.w_anchor_static
                anchor_diff = 0.0
                if track_id in self.anchor_positions:
                    ax, ay = self.anchor_positions[track_id]
                    anchor_diff = self._distance((int(px), int(py)), (int(ax), int(ay)))
                conf = confidences[det_idx]
                total = (
                    w_d * dist
                    + w_c_eff * color_diff
                    + w_m_eff * motion_diff
                    + w_anchor_eff * anchor_diff
                    - self.confidence_scale * conf
                )

                # Classify which cue dominated (for debug)
                if motion_diff < dist * 0.6 and is_moving:
                    kind = "motion"
                elif dist <= self.max_distance * 0.4 and color_diff > self.color_similarity_threshold * 0.6:
                    kind = "distance"
                elif color_diff <= self.color_similarity_threshold * 0.5 and dist > self.max_distance * 0.4:
                    kind = "color"
                else:
                    kind = "mixed"

                candidates.append((total, track_id, det_idx, kind))

        candidates.sort(key=lambda item: item[0])
        for _, track_id, det_idx, kind in candidates:
            if track_id in unmatched_tracks and det_idx in unmatched_detections:
                assignments.append((track_id, det_idx))
                unmatched_tracks.remove(track_id)
                unmatched_detections.remove(det_idx)
                if self.debug:
                    print(f"[TRACK] matched track_id={track_id} det_idx={det_idx}: {kind}-led")

        for track_id, det_idx in assignments:
            self._apply_detection_to_track(track_id, det_idx, positions, colors, labels)

        # Global re-ID: color-only (skipped while frozen or for locked tracks).
        if not frozen:
            reid_pairs: List[Tuple[float, int, int]] = []
            for det_idx in unmatched_detections:
                det_hist = np.asarray(colors[det_idx], dtype=np.float64).reshape(-1)
                for track_id in unmatched_tracks:
                    if self.tracks[track_id].get("locked", False):
                        continue
                    if self.tracks[track_id].get("identity_locked", False):
                        continue
                    tr_hist = self._as_color_hist(self.tracks[track_id]["color_feature"])
                    color_diff = self._bhattacharyya_distance(tr_hist, det_hist)
                    if color_diff < self.reid_color_threshold:
                        reid_pairs.append((color_diff, det_idx, track_id))
            reid_pairs.sort(key=lambda item: item[0])
            for color_diff, det_idx, track_id in reid_pairs:
                if det_idx in unmatched_detections and track_id in unmatched_tracks:
                    self._apply_detection_to_track(track_id, det_idx, positions, colors, labels)
                    unmatched_detections.remove(det_idx)
                    unmatched_tracks.remove(track_id)
                    if self.debug:
                        print(
                            f"[TRACK] re-ID by color track_id={track_id} det_idx={det_idx} "
                            f"color_diff={color_diff:.3f}"
                        )

        to_remove: List[int] = []
        for track_id in unmatched_tracks:
            missed = int(self.tracks[track_id]["missed"]) + 1
            self.tracks[track_id]["missed"] = missed
            if missed > 0:
                self.tracks[track_id]["micro_move_frames"] = 0
                self.tracks[track_id]["identity_locked"] = False
            if missed > self.max_missed:
                to_remove.append(track_id)
        for track_id in to_remove:
            self._archive_track_to_lost(track_id, frame_id)

        # Temporal history revive (skipped while frozen).
        if not frozen:
            history_pairs: List[Tuple[float, int, int]] = []
            for det_idx in list(unmatched_detections):
                det_hist = np.asarray(colors[det_idx], dtype=np.float64).reshape(-1)
                for hist_id, hist in self.track_history.items():
                    if hist_id in self.tracks:
                        continue
                    frame_gap = frame_id - int(hist["last_seen"])
                    if frame_gap > self.max_history:
                        continue
                    hh = self._as_color_hist(hist["color"])
                    color_diff = self._bhattacharyya_distance(hh, det_hist)
                    history_pairs.append((color_diff, det_idx, hist_id))
            history_pairs.sort(key=lambda item: item[0])
            used_history_ids: set = set()
            for color_diff, det_idx, hist_id in history_pairs:
                if det_idx not in unmatched_detections or hist_id in used_history_ids:
                    continue
                if hist_id in self.tracks:
                    continue
                if color_diff >= self.history_reid_max_diff:
                    continue
                hist = self.track_history.get(hist_id)
                if hist is None:
                    continue
                self._spawn_track_from_history(
                    hist_id, det_idx, positions, colors, labels, hist
                )
                unmatched_detections.remove(det_idx)
                used_history_ids.add(hist_id)
                if self.debug:
                    print(f"[REID] best_diff={color_diff:.3f}")

        # Lost-track ReID (fallback before minting new IDs; does not alter greedy / color re-ID above).
        if not frozen:
            lost_pairs: List[Tuple[float, float, int, int, Dict[str, object]]] = []
            for det_idx in list(unmatched_detections):
                px, py = positions[det_idx]
                det_hist = np.asarray(colors[det_idx], dtype=np.float64).reshape(-1)
                for lost_id, entry in self.lost_tracks.items():
                    lx, ly = entry["last_position"]  # type: ignore[index]
                    dist = self._distance((int(px), int(py)), (int(lx), int(ly)))
                    lost_h = self._as_color_hist(entry["color_feature"])
                    color_diff = self._bhattacharyya_distance(lost_h, det_hist)
                    if (
                        dist < self.lost_reid_max_distance
                        and color_diff < self.lost_reid_max_color_diff
                    ):
                        lost_pairs.append(
                            (dist, color_diff, det_idx, lost_id, entry)
                        )
            lost_pairs.sort(key=lambda item: (item[0], item[1]))
            used_lost_ids: set = set()
            for dist, color_diff, det_idx, lost_id, entry in lost_pairs:
                if det_idx not in unmatched_detections:
                    continue
                if lost_id in used_lost_ids:
                    continue
                self._rehydrate_track_from_lost(
                    lost_id, det_idx, positions, colors, labels, entry
                )
                unmatched_detections.remove(det_idx)
                used_lost_ids.add(lost_id)
                self.lost_tracks.pop(lost_id, None)
                print(f"[REID] Recovered track_id={lost_id}")

        if not frozen:
            for det_idx in list(unmatched_detections):
                track_id = self.next_id
                self.next_id += 1
                if self.debug:
                    bd = self._best_history_color_diff(det_idx, colors, frame_id)
                    if bd == float("inf"):
                        print("[REID] best_diff=inf (new ID, no eligible history)")
                    else:
                        print(f"[REID] best_diff={bd:.3f} (new ID)")

                ch = np.asarray(colors[det_idx], dtype=np.float32).copy()
                pos = positions[det_idx]
                lab = labels[det_idx]
                lh = deque(maxlen=self.label_history_len)
                lh.append(lab)
                self.tracks[track_id] = {
                    "position": pos,
                    "previous_position": (int(pos[0]), int(pos[1])),
                    "velocity": (0.0, 0.0),
                    "color_feature": ch,
                    "label": lab,
                    "label_history": lh,
                    "static_frames": 0,
                    "locked": False,
                    "missed": 0,
                    "identity_locked": False,
                    "micro_move_frames": 0,
                }
                self._update_identity_lock(track_id)

        tracked_objects: List[TrackedObject] = []
        for track_id, track_data in self.tracks.items():
            if int(track_data["missed"]) == 0:
                x, y = track_data["position"]  # type: ignore[index]
                label = self._majority_label(track_id)
                tracked_objects.append((track_id, x, y, label))

        # Refresh temporal memory for visible tracks; prune stale entries.
        for track_id, track_data in self.tracks.items():
            if int(track_data["missed"]) == 0:
                cf = track_data["color_feature"]  # type: ignore[index]
                pos = track_data["position"]  # type: ignore[index]
                self.track_history[track_id] = {
                    "color": np.asarray(cf, dtype=np.float32).copy(),
                    "position": (int(pos[0]), int(pos[1])),
                    "last_seen": frame_id,
                }
        stale = [
            tid
            for tid, h in self.track_history.items()
            if frame_id - int(h["last_seen"]) > self.max_history
        ]
        for tid in stale:
            self.track_history.pop(tid, None)

        # Spatial anchors: update slowly only when nearly static (low speed).
        for track_id, track_data in self.tracks.items():
            if int(track_data["missed"]) != 0:
                continue
            vx, vy = float(track_data["velocity"][0]), float(track_data["velocity"][1])
            speed = sqrt(vx * vx + vy * vy)
            if speed >= self.static_speed_threshold:
                continue
            px, py = track_data["position"]  # type: ignore[index]
            ix, iy = int(px), int(py)
            a = self.anchor_ema_alpha
            if track_id not in self.anchor_positions:
                self.anchor_positions[track_id] = (float(ix), float(iy))
            else:
                ox, oy = self.anchor_positions[track_id]
                self.anchor_positions[track_id] = (
                    (1.0 - a) * ox + a * float(ix),
                    (1.0 - a) * oy + a * float(iy),
                )

        tracked_objects.sort(key=lambda item: item[0])
        return tracked_objects

    def _apply_detection_to_track(
        self,
        track_id: int,
        det_idx: int,
        positions: List[Tuple[int, int]],
        colors: List[np.ndarray],
        labels: List[str],
    ) -> None:
        new_h = colors[det_idx]
        old_h = self.tracks[track_id]["color_feature"]  # type: ignore[index]
        self.tracks[track_id]["color_feature"] = self._merge_hist_ema(
            old_h, new_h, self.color_ema_alpha
        )
        old_pos = self.tracks[track_id]["position"]  # type: ignore[index]
        new_pos = positions[det_idx]
        self.tracks[track_id]["previous_position"] = (int(old_pos[0]), int(old_pos[1]))
        self.tracks[track_id]["velocity"] = (
            float(new_pos[0] - old_pos[0]),
            float(new_pos[1] - old_pos[1]),
        )
        self.tracks[track_id]["position"] = new_pos
        self.tracks[track_id]["label"] = labels[det_idx]
        self._append_label(track_id, labels[det_idx])
        self.tracks[track_id]["missed"] = 0
        self._update_lock_state(track_id)
        self._update_identity_lock(track_id)

    def _match_identity_locked_tracks(
        self,
        unmatched_tracks: set,
        unmatched_detections: set,
        positions: List[Tuple[int, int]],
    ) -> List[Tuple[int, int]]:
        """Nearest-det assignment for identity-locked tracks only (greedy by distance)."""
        locked_ids = [
            tid
            for tid in unmatched_tracks
            if self.tracks[tid].get("identity_locked", False)
        ]
        if not locked_ids:
            return []
        pairs: List[Tuple[float, int, int]] = []
        for tid in locked_ids:
            tx, ty = self.tracks[tid]["position"]  # type: ignore[index]
            for d_idx in unmatched_detections:
                d = self._distance((int(tx), int(ty)), positions[d_idx])
                pairs.append((d, tid, d_idx))
        pairs.sort(key=lambda x: x[0])
        out: List[Tuple[int, int]] = []
        used_t: set = set()
        used_d: set = set()
        for d, tid, d_idx in pairs:
            if tid in used_t or d_idx in used_d:
                continue
            if tid not in unmatched_tracks or d_idx not in unmatched_detections:
                continue
            if d > self.max_distance:
                continue
            out.append((tid, d_idx))
            used_t.add(tid)
            used_d.add(d_idx)
        return out

    def _update_identity_lock(self, track_id: int) -> None:
        td = self.tracks[track_id]
        ox, oy = int(td["previous_position"][0]), int(td["previous_position"][1])  # type: ignore[index]
        px, py = int(td["position"][0]), int(td["position"][1])  # type: ignore[index]
        disp = self._distance((ox, oy), (px, py))
        if disp < self.identity_lock_displacement_px:
            td["micro_move_frames"] = int(td.get("micro_move_frames", 0)) + 1
        else:
            td["micro_move_frames"] = 0
            td["identity_locked"] = False
        if int(td["micro_move_frames"]) >= self.identity_lock_frames:
            td["identity_locked"] = True

    def _spawn_track_from_history(
        self,
        track_id: int,
        det_idx: int,
        positions: List[Tuple[int, int]],
        colors: List[np.ndarray],
        labels: List[str],
        hist: Dict[str, object],
    ) -> None:
        old_h = self._as_color_hist(hist["color"])
        new_h = colors[det_idx]
        merged = self._merge_hist_ema(old_h, new_h, self.color_ema_alpha)
        pos = positions[det_idx]
        lab = labels[det_idx]
        lh = deque(maxlen=self.label_history_len)
        lh.append(lab)
        self.tracks[track_id] = {
            "position": pos,
            "previous_position": (int(pos[0]), int(pos[1])),
            "velocity": (0.0, 0.0),
            "color_feature": merged,
            "label": lab,
            "label_history": lh,
            "static_frames": 0,
            "locked": False,
            "missed": 0,
            "identity_locked": False,
            "micro_move_frames": 0,
        }
        self._update_lock_state(track_id)
        self._update_identity_lock(track_id)
        self.lost_tracks.pop(track_id, None)

    def _archive_track_to_lost(self, track_id: int, frame_id: int) -> None:
        self.anchor_positions.pop(track_id, None)
        td = self.tracks.pop(track_id)
        px, py = td["position"]  # type: ignore[index]
        cf = np.asarray(td["color_feature"], dtype=np.float32).copy()
        self.lost_tracks[track_id] = {
            "id": track_id,
            "last_position": (int(px), int(py)),
            "color_feature": cf,
            "label": str(td["label"]),
            "last_seen_frame": frame_id,
        }

    def _prune_lost_tracks(self, frame_id: int) -> None:
        stale = [
            tid
            for tid, e in self.lost_tracks.items()
            if frame_id - int(e["last_seen_frame"]) > self.lost_track_ttl_frames
        ]
        for tid in stale:
            self.lost_tracks.pop(tid, None)

    def _rehydrate_track_from_lost(
        self,
        track_id: int,
        det_idx: int,
        positions: List[Tuple[int, int]],
        colors: List[np.ndarray],
        labels: List[str],
        lost_entry: Dict[str, object],
    ) -> None:
        old_h = self._as_color_hist(lost_entry["color_feature"])
        new_h = colors[det_idx]
        merged = self._merge_hist_ema(old_h, new_h, self.color_ema_alpha)
        pos = positions[det_idx]
        lab = labels[det_idx]
        lh = deque(maxlen=self.label_history_len)
        lh.append(lab)
        self.tracks[track_id] = {
            "position": pos,
            "previous_position": (int(pos[0]), int(pos[1])),
            "velocity": (0.0, 0.0),
            "color_feature": merged,
            "label": lab,
            "label_history": lh,
            "static_frames": 0,
            "locked": False,
            "missed": 0,
            "identity_locked": False,
            "micro_move_frames": 0,
        }
        self._update_lock_state(track_id)
        self._update_identity_lock(track_id)

    def _append_label(self, track_id: int, label: str) -> None:
        td = self.tracks[track_id]
        if "label_history" not in td:
            td["label_history"] = deque(maxlen=self.label_history_len)
        td["label_history"].append(label)

    def _majority_label(self, track_id: int) -> str:
        td = self.tracks[track_id]
        hist = td.get("label_history")
        if not hist or len(hist) == 0:
            return str(td["label"])
        return Counter(hist).most_common(1)[0][0]

    def _update_lock_state(self, track_id: int) -> None:
        td = self.tracks[track_id]
        vx, vy = float(td["velocity"][0]), float(td["velocity"][1])
        speed = sqrt(vx * vx + vy * vy)
        if speed < self.static_speed_threshold:
            td["static_frames"] = int(td.get("static_frames", 0)) + 1
        else:
            td["static_frames"] = 0
            td["locked"] = False
        if int(td["static_frames"]) >= self.static_lock_frames:
            td["locked"] = True

    def _best_history_color_diff(
        self,
        det_idx: int,
        colors: List[np.ndarray],
        frame_id: int,
    ) -> float:
        """Minimum Bhattacharyya distance to any eligible history slot (debug: new ID)."""
        det_hist = np.asarray(colors[det_idx], dtype=np.float64).reshape(-1)
        best = float("inf")
        for hist_id, hist in self.track_history.items():
            if hist_id in self.tracks:
                continue
            if frame_id - int(hist["last_seen"]) > self.max_history:
                continue
            hh = self._as_color_hist(hist["color"])
            if hh.size != COLOR_HIST_BINS:
                continue
            cd = self._bhattacharyya_distance(hh, det_hist)
            if cd < best:
                best = cd
        return best

    @staticmethod
    def _as_color_hist(obj: object) -> np.ndarray:
        """16-bin L1-normalized hue histogram; wrong-sized legacy features → uniform."""
        h = np.asarray(obj, dtype=np.float64).reshape(-1)
        if h.size != COLOR_HIST_BINS:
            return _uniform_color_hist()
        s = float(h.sum())
        if s < 1e-12:
            return _uniform_color_hist()
        h = (h / s).astype(np.float32)
        return h

    @staticmethod
    def _merge_hist_ema(
        old: object, new: object, alpha: float
    ) -> np.ndarray:
        o = BallTracker._as_color_hist(old).astype(np.float64)
        n = np.asarray(new, dtype=np.float64).reshape(-1)
        if n.size != COLOR_HIST_BINS:
            n = _uniform_color_hist().astype(np.float64)
        else:
            sn = float(n.sum())
            if sn > 1e-12:
                n = n / sn
            else:
                n = np.full(COLOR_HIST_BINS, 1.0 / COLOR_HIST_BINS, dtype=np.float64)
        merged = (1.0 - float(alpha)) * o + float(alpha) * n
        sm = float(merged.sum())
        if sm > 1e-12:
            merged /= sm
        else:
            merged[:] = 1.0 / COLOR_HIST_BINS
        return merged.astype(np.float32)

    @staticmethod
    def _bhattacharyya_distance(p: np.ndarray, q: np.ndarray) -> float:
        """
        Bhattacharyya distance sqrt(1 - BC) for L1-normalized histograms p, q.
        BC = sum_i sqrt(p_i * q_i). Returns value in [0, 1].
        """
        p = np.asarray(p, dtype=np.float64).reshape(-1)
        q = np.asarray(q, dtype=np.float64).reshape(-1)
        if p.size != q.size or p.size != COLOR_HIST_BINS:
            p = BallTracker._as_color_hist(p).astype(np.float64)
            q = BallTracker._as_color_hist(q).astype(np.float64)
        bc = float(np.sum(np.sqrt(np.maximum(p * q, 0.0))))
        bc = min(1.0, max(0.0, bc))
        return float(np.sqrt(max(0.0, 1.0 - bc)))

    def _tracking_positions(
        self, image_centers: List[Tuple[int, int]]
    ) -> List[Tuple[int, int]]:
        """Fallback: track in image space when pipeline does not pass mapped_positions."""
        return list(image_centers)

    @staticmethod
    def _center_from_box(detection: Detection) -> Tuple[int, int]:
        if len(detection) == 8:
            _, _, _, _, cx, cy, _, _ = detection
            return int(cx), int(cy)
        if len(detection) == 6:
            x1, y1, x2, y2, _, _ = detection
            return ((x1 + x2) // 2, (y1 + y2) // 2)
        raise ValueError("Unexpected detection format")

    @staticmethod
    def _bbox_from_detection(detection: Detection) -> Tuple[int, int, int, int]:
        if len(detection) == 8:
            x1, y1, x2, y2, _, _, _, _ = detection
            return int(x1), int(y1), int(x2), int(y2)
        if len(detection) == 6:
            x1, y1, x2, y2, _, _ = detection
            return int(x1), int(y1), int(x2), int(y2)
        raise ValueError("Unexpected detection format")

    @staticmethod
    def _label_from_detection(detection: Detection) -> str:
        if len(detection) == 8:
            return str(detection[6])
        if len(detection) == 6:
            return str(detection[4])
        raise ValueError("Unexpected detection format")

    @staticmethod
    def _confidence_from_detection(detection: Detection) -> float:
        if len(detection) == 8:
            return float(detection[7])
        if len(detection) == 6:
            return float(detection[5])
        raise ValueError("Unexpected detection format")

    @staticmethod
    def _distance(p1: Tuple[int, int], p2: Tuple[int, int]) -> float:
        return sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)
