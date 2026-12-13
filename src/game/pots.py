"""Pot detection and ball counting.

A ball is potted when either
  * it vanishes near a pocket while moving toward it (occlusion), or
  * it vanishes near a pocket during a shot and its spot shows bare cloth, with no new ball seen
    anywhere since (vanish: a ball next to a pocket can drop between two processed frames), or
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
        # A track missing this long is forgotten: the tracker dropped it long before (it never comes back under
        # its id), and without a new rack to clear them, a fixed camera's 3 hours leave thousands to check per frame
        self.forget_frames = 300
        self.occlusion_min_frames = 31
        self.direction_min_alignment = 0.5  # cosine(velocity, direction to pocket)

        # Vanish: no motion needed, but the spot must show bare cloth and no new ball may have appeared
        self.vanish_min_frames = 8
        self.vanish_max_frames = 31  # only right after the loss: an old loss is not a pot now
        self.seen_ids: set = set()
        self.seen_at_loss: dict[int, set | None] = {}  # ids seen before this ball went missing; None = a new one appeared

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

        # Ball count: a hidden ball this close to a pocket is not counted (a dark pocket mouth never looks bare)
        self.count_pocket_exclusion = 2.5  # x pocket_radius

    # ----------------------------------------------------------------- resets

    def reset_occlusion(self) -> None:
        self.missing_frames.clear()
        self.seen_ids.clear()
        self.seen_at_loss.clear()
        self.last_positions.clear()
        self.motion.last_seen_moving.clear()
        self.motion.prev_positions.clear()  # else old ids come back as "missing" ghosts
        self.motion.prev_velocities.clear()
        self.was_active_when_lost.clear()
        self.track_labels.clear()

    def new_rack(self) -> None:
        self.potted.clear()
        self.candidates.clear()
        self.recently_potted.clear()
        self.reset_occlusion()

    def _forget(self, tid: int) -> None:
        self.motion.forget(tid)
        for d in (self.missing_frames, self.last_positions, self.was_active_when_lost, self.track_labels,
                  self.seen_at_loss):
            d.pop(tid, None)

    # ---------------------------------------------------------- per frame

    def update_presence(self, objects: list, current_ids: set, shot_active: bool, scale) -> None:
        """Refresh visible balls; count missing frames for the rest (runs before motion is updated)."""
        prior = set(self.last_positions) | set(self.missing_frames) | set(self.motion.prev_positions)
        for tid, seen in self.seen_at_loss.items():
            if seen is not None and current_ids - seen:
                self.seen_at_loss[tid] = None  # a ball nobody had seen showed up: maybe this one, elsewhere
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
            if prev_missing >= self.forget_frames:
                self._forget(tid)
                self.seen_ids.discard(tid)
                continue
            self.missing_frames[tid] = prev_missing + 1
            if prev_missing == 0:
                self.was_active_when_lost[tid] = self.motion.last_seen_moving.get(tid, False) or shot_active
                self.seen_at_loss[tid] = None if current_ids - self.seen_ids else set(self.seen_ids)
                pos = self.last_positions[tid]
                print(f"[OCCLUDE] track_id={tid} last_pos={pos} dist_to_pocket={nearest_pocket(*pos)[0]:.0f} "
                      f"pocket_radius={scale.pocket_radius:.0f} was_active={self.was_active_when_lost[tid]}")
        self.seen_ids |= current_ids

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
                    scale, frame_id: int, spot_is_bare=None) -> list:
        """Occlusion and vanish pots, then pocket-zone pots. Returns the ids potted this frame.

        spot_is_bare(tx, ty) -> bool: the image shows bare cloth there (None turns the vanish rule off).
        """
        newly: list = []

        def confirm(tid: int, how: str = "") -> None:
            if not in_shot_window or tid in self.potted or is_cueball(self.track_labels.get(tid, "")):
                return  # a scratched cue ball comes back: never a pot
            self.potted.add(tid)
            self.candidates.pop(tid, None)
            pos = self.last_positions.get(tid)
            if pos is not None:
                self.recently_potted[tid] = {"pos": (float(pos[0]), float(pos[1])), "confirmed_frame": frame_id}
            self._forget(tid)
            newly.append(tid)
            print(f"[POCKET] Ball {tid} confirmed at frame {frame_id}{how}")

        # Missing balls: occlusion (moving toward a pocket), then vanish (spot near a pocket is bare)
        for tid in list(self.missing_frames.keys()):
            if tid in current_ids:
                continue
            if self._eligible_by_occlusion(tid, scale):
                confirm(tid)
            elif self._eligible_by_vanish(tid, current_ids, scale, spot_is_bare):
                confirm(tid, " (vanished)")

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
        """Missing long enough, moving when lost, and either heading toward a pocket within reach
        (fast balls blur out well before the pocket) or, with no usable velocity, lost inside a pocket."""
        if self.missing_frames.get(tid, 0) < self.occlusion_min_frames:
            return False
        pos = self.last_positions.get(tid)
        if pos is None:
            return False
        lx, ly = pos
        dist, (px, py) = nearest_pocket(lx, ly)
        if dist >= scale.pocket_reach_px or not self.was_active_when_lost.get(tid, False):
            return False
        vx, vy = self.motion.prev_velocities.get(tid, (0.0, 0.0))
        speed = math.hypot(vx, vy)
        if speed <= 1e-3 or dist <= 1e-3:
            return dist < scale.pocket_radius
        return (vx * (px - lx) + vy * (py - ly)) / (speed * dist) >= self.direction_min_alignment

    def _eligible_by_vanish(self, tid: int, current_ids: set, scale, spot_is_bare) -> bool:
        """Lost near a pocket during a shot, its spot now shows bare cloth (it left, not hidden), and no
        ball has appeared that was not seen before it went missing (it did not roll on elsewhere)."""
        if spot_is_bare is None or not self.vanish_min_frames <= self.missing_frames.get(tid, 0) <= self.vanish_max_frames:
            return False
        pos = self.last_positions.get(tid)
        if pos is None or not self.was_active_when_lost.get(tid, False):
            return False
        if nearest_pocket(*pos)[0] >= scale.pocket_reach_px:
            return False
        if self.seen_at_loss.get(tid) is None:
            return False
        return bool(spot_is_bare(*pos))

    # ------------------------------------------------------------- counting

    def count_balls_on_table(self, objects: list, spot_is_bare, scale) -> int:
        """Visible balls + hidden ones, cue ball included.

        A missing ball still counts while its last spot is covered (player, arm, cue): it is hidden, not gone.
        It does not count once that spot shows bare cloth (it rolled on, or was potted), when a ball is seen
        there again under another id, or when the spot is in a pocket mouth.
        spot_is_bare(tx, ty) -> bool: the image shows bare cloth at that table point.
        """
        same_ball_px = scale.ball_radius_table_px * 2.0
        visible = {tid for tid, *_ in objects}
        counted = [(float(x), float(y)) for _, x, y, _ in objects]
        for tid, mf in self.missing_frames.items():
            if mf == 0 or tid in visible or tid in self.potted:
                continue
            pos = self.last_positions.get(tid)
            if pos is None or nearest_pocket(*pos)[0] < scale.pocket_radius * self.count_pocket_exclusion:
                continue
            if spot_is_bare(*pos):
                continue
            if any(math.hypot(pos[0] - cx, pos[1] - cy) < same_ball_px for cx, cy in counted):
                continue
            counted.append(pos)
        return len(counted)
