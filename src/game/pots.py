"""Pot detection and ball counting.

A ball is potted when either
  * it vanishes near a pocket while moving toward it (occlusion), or
  * it stays visible deep in a pocket zone until it stops (pocket zone).
A pot is undone if the ball reappears at the same spot shortly after.
"""
import math
from math import sqrt

from game.labels import is_cueball
from preprocessing.table_mapper import TableMapper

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


class PotDetector:
    def __init__(self, fps: float, motion, scale) -> None:
        self.motion = motion  # BallMotion: positions/velocities are read, and forgotten on a pot

        # Occlusion
        self.missing_frames: dict[int, int] = {}
        self.last_positions: dict[int, tuple[float, float]] = {}
        self.was_active_when_lost: dict[int, bool] = {}
        self.track_labels: dict[int, str] = {}
        self.occlusion_min_frames = 31
        self.far_prune_frames = 200
        self.direction_min_alignment = 0.35  # cosine(velocity, direction to pocket)

        # Pocket zones and undo
        self.candidates: dict = {}
        self.potted: set = set()
        self.recently_potted: dict[int, dict] = {}
        self.undo_window_frames = int(round(fps * 3.0))
        self.undo_radius_px = scale.ball_radius_table_px * 2.0  # fixed at start, not rescaled
        self.candidate_min_frames = 5
        self.confirm_wait_frames = 10
        self.total_in_zone_frames = 15
        self.min_inner_frames = 5

        # HUD ball count (debounced)
        self.count_stable_frames = 10
        self._reset_count()

    # ----------------------------------------------------------------- resets

    def _reset_count(self) -> None:
        self._balls_display: int | None = None
        self._balls_candidate: int | None = None
        self._balls_candidate_frames = 0

    def reset_occlusion(self) -> None:
        self.missing_frames.clear()
        self.last_positions.clear()
        self.motion.last_seen_moving.clear()
        self.was_active_when_lost.clear()
        self.track_labels.clear()
        self._reset_count()

    def new_rack(self) -> None:
        self.potted.clear()
        self.candidates.clear()
        self.recently_potted.clear()
        self.reset_occlusion()

    def _forget(self, tid: int) -> None:
        self.motion.forget(tid)
        for d in (self.missing_frames, self.last_positions, self.was_active_when_lost, self.track_labels):
            d.pop(tid, None)

    # ---------------------------------------------------------- per frame

    def update_presence(self, objects: list, current_ids: set, shot_active: bool, scale) -> None:
        """Refresh visible balls; count missing frames for the rest (runs before motion is updated)."""
        prior = set(self.last_positions) | set(self.missing_frames) | set(self.motion.prev_positions)
        for tid, x, y, label in objects:
            self.missing_frames[tid] = 0
            self.last_positions[tid] = (float(x), float(y))
            self.track_labels[tid] = label
        for tid in prior:
            if tid in current_ids:
                continue
            if tid not in self.last_positions:
                pp = self.motion.prev_positions.get(tid)
                if pp is None:
                    continue
                self.last_positions[tid] = (float(pp[0]), float(pp[1]))
            prev_missing = self.missing_frames.get(tid, 0)
            self.missing_frames[tid] = prev_missing + 1
            if prev_missing == 0:
                self.was_active_when_lost[tid] = self.motion.last_seen_moving.get(tid, False) or shot_active
                pos = self.last_positions[tid]
                print(f"[OCCLUDE] track_id={tid} last_pos={pos} dist_to_pocket={nearest_pocket(*pos)[0]:.0f} "
                      f"pocket_radius={scale.pocket_radius:.0f} was_active={self.was_active_when_lost[tid]}")

    def check_undo(self, objects: list, frame_id: int) -> None:
        """A potted ball that reappears at the same spot soon after was a false pot."""
        for tid in [t for t, e in self.recently_potted.items() if frame_id - e["confirmed_frame"] > self.undo_window_frames]:
            del self.recently_potted[tid]
        for tid, entry in list(self.recently_potted.items()):
            ex, ey = entry["pos"]
            if any(math.hypot(float(x) - ex, float(y) - ey) <= self.undo_radius_px for _, x, y, _ in objects):
                self.potted.discard(tid)
                del self.recently_potted[tid]
                print(f"[POT UNDO] track_id={tid} reappeared near ({ex:.0f},{ey:.0f}) at frame {frame_id}")

    def drop_far_candidates(self, objects: list, scale) -> None:
        """At shot end, forget zone candidates that are no longer near a pocket."""
        visible = {tid: (float(x), float(y)) for tid, x, y, _ in objects}
        for tid in list(self.candidates.keys()):
            pos = visible.get(tid) or self.last_positions.get(tid)
            if pos is None or nearest_pocket(pos[0], pos[1])[0] >= scale.pocket_outer_radius_px:
                del self.candidates[tid]

    def update_pots(self, objects: list, current_ids: set, *, shot_active: bool, in_shot_window: bool,
                    scale, frame_id: int) -> list:
        """Occlusion pots, then pocket-zone pots. Returns the ids potted this frame."""
        newly: list = []

        def confirm(tid: int) -> None:
            if not in_shot_window or tid in self.potted:
                return
            self.potted.add(tid)
            self.candidates.pop(tid, None)
            pos = self.last_positions.get(tid)
            if pos is not None:
                self.recently_potted[tid] = {"pos": (float(pos[0]), float(pos[1])), "confirmed_frame": frame_id}
            self._forget(tid)
            newly.append(tid)
            print(f"[POCKET] Ball {tid} confirmed at frame {frame_id}")

        # Occlusion: missing balls
        for tid in list(self.missing_frames.keys()):
            if tid in current_ids:
                continue
            self._prune_if_far(tid, scale)
            if tid in self.missing_frames and self._eligible_by_occlusion(tid, scale):
                confirm(tid)

        # Pocket zones: visible ball lingering in a pocket (then still, deep inside)
        if not shot_active:
            return newly
        for tid in list(self.candidates.keys()):
            if tid in self.potted:
                del self.candidates[tid]
            elif tid not in current_ids:
                if self.candidates[tid]["confirmed"]:
                    confirm(tid)
                else:
                    del self.candidates[tid]

        for tid, x, y, _label in objects:
            if tid in self.potted:
                continue
            dist = nearest_pocket(float(x), float(y))[0]
            if dist >= scale.pocket_outer_radius_px:
                self.candidates.pop(tid, None)
                continue
            c = self.candidates.get(tid)
            if c is None:
                c = self.candidates[tid] = {"frames_in_pocket": 0, "confirmed": False,
                                            "frames_since_candidate": 0, "inside_pocket_frames": 0}
            c["frames_in_pocket"] += 1
            if dist < scale.pocket_inner_radius_px:
                c["inside_pocket_frames"] += 1
            if c["confirmed"]:
                c["frames_since_candidate"] += 1
            elif c["frames_in_pocket"] > self.candidate_min_frames:
                c["confirmed"] = True
            else:
                continue
            if (c["frames_since_candidate"] >= self.confirm_wait_frames
                    and c["frames_in_pocket"] > self.total_in_zone_frames
                    and self.motion.last_frame_move.get(tid, 0.0) < scale.pocket_still_speed_px
                    and c["inside_pocket_frames"] >= self.min_inner_frames):
                confirm(tid)
        return newly

    def _eligible_by_occlusion(self, tid: int, scale) -> bool:
        """Missing long enough, last seen near a pocket, moving when lost, and heading toward the pocket."""
        if self.missing_frames.get(tid, 0) < self.occlusion_min_frames:
            return False
        pos = self.last_positions.get(tid)
        if pos is None:
            return False
        lx, ly = pos
        dist, (px, py) = nearest_pocket(lx, ly)
        if dist >= scale.pocket_radius or not self.was_active_when_lost.get(tid, False):
            return False
        vel = self.motion.prev_velocities.get(tid)
        if vel is not None:
            vx, vy = vel
            speed = math.hypot(vx, vy)
            to_x, to_y = px - lx, py - ly
            to_len = math.hypot(to_x, to_y)
            if speed > 1e-3 and to_len > 1e-3:
                if (vx * to_x + vy * to_y) / (speed * to_len) < self.direction_min_alignment:
                    return False
        return True

    def _prune_if_far(self, tid: int, scale) -> None:
        """Forget long-missing balls that were nowhere near a pocket."""
        if self.missing_frames.get(tid, 0) < self.far_prune_frames:
            return
        pos = self.last_positions.get(tid)
        if pos is None or nearest_pocket(*pos)[0] > scale.pocket_radius * 1.5:
            self._forget(tid)

    # ------------------------------------------------------------- counting

    def _count_balls_on_table(self, objects: list) -> int:
        """Visible object balls + hidden ones that were still when lost (cue ball excluded)."""
        visible = {tid for tid, _, _, lab in objects if not is_cueball(lab)}
        hidden = sum(
            1 for tid, mf in self.missing_frames.items()
            if mf > 0 and tid not in visible and tid not in self.potted
            and not is_cueball(self.track_labels.get(tid, ""))
            and not self.was_active_when_lost.get(tid, False)
        )
        return len(visible) + hidden

    def stable_ball_count(self, objects: list) -> int:
        """Ball count for the HUD; a new value must hold for a few frames before it shows."""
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
            if self._balls_candidate_frames >= self.count_stable_frames:
                self._balls_display, self._balls_candidate, self._balls_candidate_frames = raw, None, 0
        return self._balls_display
