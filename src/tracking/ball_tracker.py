from __future__ import annotations

from collections import Counter, deque
from math import sqrt
from typing import Dict, List, Tuple

import cv2
import numpy as np

# (track_id, x_table, y_table, label)
TrackedObject = Tuple[int, int, int, str]

COLOR_HIST_BINS = 16


def _uniform_hist() -> np.ndarray:
    return np.full(COLOR_HIST_BINS, 1.0 / COLOR_HIST_BINS, dtype=np.float32)


def extract_color_feature(frame: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> np.ndarray:
    """16-bin hue histogram of the box crop, L1-normalized."""
    h_img, w_img = frame.shape[:2]
    x1c = max(0, min(int(x1), w_img - 1))
    x2c = max(0, min(int(x2), w_img))
    y1c = max(0, min(int(y1), h_img - 1))
    y2c = max(0, min(int(y2), h_img))
    if x2c <= x1c or y2c <= y1c:
        return _uniform_hist()
    hsv = cv2.cvtColor(frame[y1c:y2c, x1c:x2c], cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0], None, [COLOR_HIST_BINS], [0, 180])
    cv2.normalize(hist, hist, alpha=1.0, beta=0.0, norm_type=cv2.NORM_L1)
    out = hist.flatten().astype(np.float32)
    s = float(out.sum())
    if s < 1e-12:
        return _uniform_hist()
    return out / s


def _as_hist(obj: object) -> np.ndarray:
    h = np.asarray(obj, dtype=np.float64).reshape(-1)
    s = float(h.sum())
    if h.size != COLOR_HIST_BINS or s < 1e-12:
        return _uniform_hist()
    return (h / s).astype(np.float32)


def _merge_hist(old: object, new: object, alpha: float) -> np.ndarray:
    o = _as_hist(old).astype(np.float64)
    n = np.asarray(new, dtype=np.float64).reshape(-1)
    sn = float(n.sum())
    n = n / sn if sn > 1e-12 else np.full(COLOR_HIST_BINS, 1.0 / COLOR_HIST_BINS)
    merged = (1.0 - alpha) * o + alpha * n
    sm = float(merged.sum())
    if sm > 1e-12:
        merged /= sm
    else:
        merged[:] = 1.0 / COLOR_HIST_BINS
    return merged.astype(np.float32)


def _bhattacharyya(p: np.ndarray, q: np.ndarray) -> float:
    """sqrt(1 - sum(sqrt(p*q))) for L1-normalized histograms; 0 = identical, 1 = disjoint."""
    p = np.asarray(p, dtype=np.float64).reshape(-1)
    q = np.asarray(q, dtype=np.float64).reshape(-1)
    bc = min(1.0, max(0.0, float(np.sum(np.sqrt(np.maximum(p * q, 0.0))))))
    return float(np.sqrt(max(0.0, 1.0 - bc)))


def _dist(p1, p2) -> float:
    return sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)


class BallTracker:
    """
    Assigns persistent IDs to detections in table space.

    Per frame, in order:
      1. identity-locked (long-static) tracks take their nearest detection;
      2. greedy matching on a cost of distance + hue-histogram difference + motion
         prediction error + distance to a static anchor - confidence;
      3. color-only re-ID for leftovers (skipped while frozen after a scene cut);
      4. revive recently-seen tracks from history, then from the lost-track buffer;
      5. remaining detections become new tracks.
    """

    def __init__(
        self,
        max_distance: float = 50.0,
        max_missed: int = 5,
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
        lost_track_ttl_frames: int = 60,
        lost_reid_max_distance: float = 120.0,
        lost_reid_max_color_diff: float = 0.40,
        coast_frames: int = 3,
    ) -> None:
        self.max_distance = max_distance
        self.max_missed = max_missed
        self.color_similarity_threshold = color_similarity_threshold
        self.color_ema_alpha = color_ema_alpha
        self.confidence_scale = confidence_scale
        self.adaptive_distance_cutoff = adaptive_distance_cutoff
        self.reid_color_threshold = reid_color_threshold
        self.max_history = max_history
        self.history_reid_max_diff = history_reid_max_diff
        self.w_motion = w_motion
        self.motion_static_threshold = motion_static_threshold
        self.static_speed_threshold = static_speed_threshold
        self.static_lock_frames = static_lock_frames
        self.label_history_len = label_history_len
        self.anchor_ema_alpha = anchor_ema_alpha
        self.w_anchor_static = w_anchor_static
        self.w_anchor_moving = w_anchor_moving
        self.identity_lock_displacement_px = identity_lock_displacement_px
        self.identity_lock_frames = identity_lock_frames
        self.lost_track_ttl_frames = lost_track_ttl_frames
        self.lost_reid_max_distance = lost_reid_max_distance
        self.lost_reid_max_color_diff = lost_reid_max_color_diff
        self.coast_frames = coast_frames  # a still (locked) ball missed for <= this many frames is still reported

        self.next_id = 1
        self.freeze_frames = 0  # set by the pipeline after a scene cut
        self.tracks: Dict[int, dict] = {}
        self.track_history: Dict[int, dict] = {}  # last appearance of visible tracks
        self.lost_tracks: Dict[int, dict] = {}  # tracks dropped after max_missed
        self.anchor_positions: Dict[int, Tuple[float, float]] = {}

    def remove_track(self, track_id: int) -> None:
        """Drop a track for good (e.g. ball potted). The id is never reused."""
        self.tracks.pop(track_id, None)
        self.anchor_positions.pop(track_id, None)
        self.track_history.pop(track_id, None)
        self.lost_tracks.pop(track_id, None)

    # ------------------------------------------------------------------ update

    def update(
        self,
        frame: np.ndarray,
        detections: list,
        frame_id: int,
        positions: List[Tuple[int, int]],
    ) -> List[TrackedObject]:
        """detections: YOLODetector tuples; positions: their centers in table space (same order)."""
        self._prune_lost_tracks(frame_id)

        labels = [str(d[6]) for d in detections]
        confidences = [float(d[7]) for d in detections]
        colors = [extract_color_feature(frame, d[0], d[1], d[2], d[3]) for d in detections]

        frozen = self.freeze_frames > 0
        if frozen:
            self.freeze_frames -= 1

        unmatched_tracks = set(self.tracks.keys())
        unmatched_dets = set(range(len(positions)))

        def assign(track_id: int, det_idx: int) -> None:
            self._apply_detection(track_id, det_idx, positions, colors, labels)
            unmatched_tracks.discard(track_id)
            unmatched_dets.discard(det_idx)

        # 1. Identity-locked tracks: nearest detection only.
        for track_id, det_idx in self._match_identity_locked(unmatched_tracks, unmatched_dets, positions):
            assign(track_id, det_idx)

        # 2. Greedy matching on composite cost (lower is better).
        candidates = self._greedy_candidates(unmatched_tracks, unmatched_dets, positions, colors, confidences)
        candidates.sort(key=lambda c: c[0])
        greedy: List[Tuple[int, int]] = []
        for _cost, track_id, det_idx in candidates:
            if track_id in unmatched_tracks and det_idx in unmatched_dets:
                greedy.append((track_id, det_idx))
                unmatched_tracks.remove(track_id)
                unmatched_dets.remove(det_idx)
        for track_id, det_idx in greedy:
            self._apply_detection(track_id, det_idx, positions, colors, labels)

        # 3. Color-only re-ID for leftovers.
        if not frozen:
            pairs = []
            for det_idx in unmatched_dets:
                det_hist = np.asarray(colors[det_idx], dtype=np.float64).reshape(-1)
                for track_id in unmatched_tracks:
                    td = self.tracks[track_id]
                    if td["locked"] or td["identity_locked"]:
                        continue
                    diff = _bhattacharyya(_as_hist(td["color_feature"]), det_hist)
                    if diff < self.reid_color_threshold:
                        pairs.append((diff, det_idx, track_id))
            pairs.sort(key=lambda p: p[0])
            for _diff, det_idx, track_id in pairs:
                if det_idx in unmatched_dets and track_id in unmatched_tracks:
                    assign(track_id, det_idx)

        # Unmatched tracks age; after max_missed they move to the lost buffer.
        for track_id in list(unmatched_tracks):
            td = self.tracks[track_id]
            td["missed"] += 1
            td["micro_move_frames"] = 0
            td["identity_locked"] = False
            if td["missed"] > self.max_missed:
                self._archive_to_lost(track_id, frame_id)

        if not frozen:
            # 4a. Revive from recent appearance history.
            pairs = []
            for det_idx in unmatched_dets:
                det_hist = np.asarray(colors[det_idx], dtype=np.float64).reshape(-1)
                for hist_id, hist in self.track_history.items():
                    if hist_id in self.tracks or frame_id - hist["last_seen"] > self.max_history:
                        continue
                    pairs.append((_bhattacharyya(_as_hist(hist["color"]), det_hist), det_idx, hist_id))
            pairs.sort(key=lambda p: p[0])
            used = set()
            for diff, det_idx, hist_id in pairs:
                if det_idx not in unmatched_dets or hist_id in used or hist_id in self.tracks:
                    continue
                if diff >= self.history_reid_max_diff:
                    continue
                self._create_track(hist_id, det_idx, positions, colors, labels, prior_color=self.track_history[hist_id]["color"])
                self.lost_tracks.pop(hist_id, None)
                unmatched_dets.remove(det_idx)
                used.add(hist_id)

            # 4b. Revive from the lost-track buffer (position + color).
            pairs = []
            for det_idx in unmatched_dets:
                px, py = positions[det_idx]
                det_hist = np.asarray(colors[det_idx], dtype=np.float64).reshape(-1)
                for lost_id, entry in self.lost_tracks.items():
                    d = _dist((int(px), int(py)), entry["last_position"])
                    diff = _bhattacharyya(_as_hist(entry["color_feature"]), det_hist)
                    if d < self.lost_reid_max_distance and diff < self.lost_reid_max_color_diff:
                        pairs.append((d, diff, det_idx, lost_id))
            pairs.sort(key=lambda p: (p[0], p[1]))
            used = set()
            for _d, _diff, det_idx, lost_id in pairs:
                if det_idx not in unmatched_dets or lost_id in used:
                    continue
                entry = self.lost_tracks.pop(lost_id)
                self._create_track(lost_id, det_idx, positions, colors, labels, prior_color=entry["color_feature"])
                unmatched_dets.remove(det_idx)
                used.add(lost_id)
                print(f"[REID] Recovered track_id={lost_id}")

            # 5. New tracks.
            for det_idx in list(unmatched_dets):
                track_id = self.next_id
                self.next_id += 1
                self._create_track(track_id, det_idx, positions, colors, labels, prior_color=None)

        visible = {tid: td for tid, td in self.tracks.items() if td["missed"] == 0}
        reported = {tid: td for tid, td in self.tracks.items()
                    if td["missed"] == 0 or (td["locked"] and td["missed"] <= self.coast_frames)}
        tracked = [
            (tid, td["position"][0], td["position"][1], Counter(td["label_history"]).most_common(1)[0][0])
            for tid, td in reported.items()
        ]
        self._refresh_history(visible, frame_id)
        self._update_anchors(visible)
        tracked.sort(key=lambda t: t[0])
        return tracked

    # ---------------------------------------------------------------- matching

    def _match_identity_locked(self, unmatched_tracks, unmatched_dets, positions) -> List[Tuple[int, int]]:
        locked = [tid for tid in unmatched_tracks if self.tracks[tid]["identity_locked"]]
        pairs = []
        for tid in locked:
            tx, ty = self.tracks[tid]["position"]
            for d_idx in unmatched_dets:
                pairs.append((_dist((int(tx), int(ty)), positions[d_idx]), tid, d_idx))
        pairs.sort(key=lambda p: p[0])
        out, used_t, used_d = [], set(), set()
        for d, tid, d_idx in pairs:
            if tid in used_t or d_idx in used_d or d > self.max_distance:
                continue
            out.append((tid, d_idx))
            used_t.add(tid)
            used_d.add(d_idx)
        return out

    def _greedy_candidates(self, unmatched_tracks, unmatched_dets, positions, colors, confidences):
        candidates: List[Tuple[float, int, int]] = []
        for track_id, td in self.tracks.items():
            if track_id not in unmatched_tracks or td["identity_locked"]:
                continue
            tx, ty = td["position"]
            vx, vy = td["velocity"]
            track_hist = _as_hist(td["color_feature"])
            is_moving = _dist(td["previous_position"], (tx, ty)) > self.motion_static_threshold
            anchor = self.anchor_positions.get(track_id)
            for det_idx, (px, py) in enumerate(positions):
                if det_idx not in unmatched_dets:
                    continue
                dist = _dist((tx, ty), (px, py))
                color_diff = _bhattacharyya(track_hist, np.asarray(colors[det_idx], dtype=np.float64).reshape(-1))
                # Gate: close in space OR strong color agreement.
                if dist > self.max_distance and color_diff > self.color_similarity_threshold:
                    continue
                motion_diff = sqrt((float(tx) + float(vx) - float(px)) ** 2 + (float(ty) + float(vy) - float(py)) ** 2)
                w_d, w_c = (1.0, 25.0) if dist < self.adaptive_distance_cutoff else (0.5, 35.0)
                if is_moving:
                    w_c, w_m, w_a = w_c * 0.9, self.w_motion * 1.4, self.w_anchor_moving
                else:
                    w_c, w_m, w_a = w_c * 1.1, self.w_motion * 0.55, self.w_anchor_static
                anchor_diff = _dist((int(px), int(py)), (int(anchor[0]), int(anchor[1]))) if anchor else 0.0
                cost = (
                    w_d * dist
                    + w_c * color_diff
                    + w_m * motion_diff
                    + w_a * anchor_diff
                    - self.confidence_scale * confidences[det_idx]
                )
                candidates.append((cost, track_id, det_idx))
        return candidates

    # ------------------------------------------------------------- track state

    def _create_track(self, track_id, det_idx, positions, colors, labels, prior_color) -> None:
        pos = positions[det_idx]
        if prior_color is None:
            color = np.asarray(colors[det_idx], dtype=np.float32).copy()
        else:
            color = _merge_hist(prior_color, colors[det_idx], self.color_ema_alpha)
        self.tracks[track_id] = {
            "position": pos,
            "previous_position": (int(pos[0]), int(pos[1])),
            "velocity": (0.0, 0.0),
            "color_feature": color,
            "label_history": deque([labels[det_idx]], maxlen=self.label_history_len),
            "static_frames": 0,
            "locked": False,
            "missed": 0,
            "identity_locked": False,
            "micro_move_frames": 0,
        }
        if prior_color is not None:
            self._update_static_lock(track_id)
        self._update_identity_lock(track_id)

    def _apply_detection(self, track_id, det_idx, positions, colors, labels) -> None:
        td = self.tracks[track_id]
        td["color_feature"] = _merge_hist(td["color_feature"], colors[det_idx], self.color_ema_alpha)
        old, new = td["position"], positions[det_idx]
        td["previous_position"] = (int(old[0]), int(old[1]))
        td["velocity"] = (float(new[0] - old[0]), float(new[1] - old[1]))
        td["position"] = new
        td["label_history"].append(labels[det_idx])
        td["missed"] = 0
        self._update_static_lock(track_id)
        self._update_identity_lock(track_id)

    def _update_static_lock(self, track_id: int) -> None:
        """`locked` tracks are excluded from color-only re-ID."""
        td = self.tracks[track_id]
        vx, vy = td["velocity"]
        if sqrt(vx * vx + vy * vy) < self.static_speed_threshold:
            td["static_frames"] += 1
        else:
            td["static_frames"] = 0
            td["locked"] = False
        if td["static_frames"] >= self.static_lock_frames:
            td["locked"] = True

    def _update_identity_lock(self, track_id: int) -> None:
        """After identity_lock_frames of sub-pixel motion the track only takes its nearest detection."""
        td = self.tracks[track_id]
        p = td["position"]
        if _dist(td["previous_position"], (int(p[0]), int(p[1]))) < self.identity_lock_displacement_px:
            td["micro_move_frames"] += 1
        else:
            td["micro_move_frames"] = 0
            td["identity_locked"] = False
        if td["micro_move_frames"] >= self.identity_lock_frames:
            td["identity_locked"] = True

    def _archive_to_lost(self, track_id: int, frame_id: int) -> None:
        self.anchor_positions.pop(track_id, None)
        td = self.tracks.pop(track_id)
        px, py = td["position"]
        self.lost_tracks[track_id] = {
            "last_position": (int(px), int(py)),
            "color_feature": np.asarray(td["color_feature"], dtype=np.float32).copy(),
            "last_seen_frame": frame_id,
        }

    def _prune_lost_tracks(self, frame_id: int) -> None:
        for tid in [t for t, e in self.lost_tracks.items() if frame_id - e["last_seen_frame"] > self.lost_track_ttl_frames]:
            del self.lost_tracks[tid]

    def _refresh_history(self, visible: Dict[int, dict], frame_id: int) -> None:
        for tid, td in visible.items():
            self.track_history[tid] = {
                "color": np.asarray(td["color_feature"], dtype=np.float32).copy(),
                "last_seen": frame_id,
            }
        for tid in [t for t, h in self.track_history.items() if frame_id - h["last_seen"] > self.max_history]:
            del self.track_history[tid]

    def _update_anchors(self, visible: Dict[int, dict]) -> None:
        """Slow EMA of position while a track is nearly still."""
        a = self.anchor_ema_alpha
        for tid, td in visible.items():
            vx, vy = td["velocity"]
            if sqrt(vx * vx + vy * vy) >= self.static_speed_threshold:
                continue
            x, y = float(int(td["position"][0])), float(int(td["position"][1]))
            if tid not in self.anchor_positions:
                self.anchor_positions[tid] = (x, y)
            else:
                ox, oy = self.anchor_positions[tid]
                self.anchor_positions[tid] = ((1.0 - a) * ox + a * x, (1.0 - a) * oy + a * y)
