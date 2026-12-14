"""Ball identity by color.

Every ball of the set has its own color, so once the colors are learned each detection can be matched to
one ball (each color used at most once per frame). That tells *which* balls are on the table, not just how
many: two touching balls seen as one box still leave the hidden one's color unaccounted for, instead of
looking like a pot.
"""
import cv2
import numpy as np


def ball_color(frame, box) -> np.ndarray | None:
    """Median LAB color of the ball's center (cloth at the box corners and specular highlights left out)."""
    x1, y1, x2, y2 = (int(v) for v in box)
    w, h = x2 - x1, y2 - y1
    if w < 4 or h < 4:
        return None
    crop = frame[max(0, y1 + h // 4):max(0, y2 - h // 4), max(0, x1 + w // 4):max(0, x2 - w // 4)]
    if crop.size == 0:
        return None
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    keep = lab[lab[:, 0] <= np.percentile(lab[:, 0], 85)]
    return np.median(keep if len(keep) else lab, axis=0)


def color_distance(a: np.ndarray, b: np.ndarray) -> float:
    """LAB distance with lightness half-weighted: table lighting changes brightness far more than hue."""
    d = np.asarray(a, np.float32) - np.asarray(b, np.float32)
    return float(np.sqrt((0.5 * d[0]) ** 2 + d[1] ** 2 + d[2] ** 2))


def color_name(lab: np.ndarray) -> str:
    """Rough name for logs only."""
    bgr = cv2.cvtColor(np.uint8([[lab]]), cv2.COLOR_LAB2BGR)[0, 0]
    h, s, v = (int(c) for c in cv2.cvtColor(np.uint8([[bgr]]), cv2.COLOR_BGR2HSV)[0, 0])
    if v < 60:
        return "black"
    if s < 50:
        return "white"
    for top, name in ((8, "red"), (20, "orange"), (35, "yellow"), (85, "green"), (125, "blue"), (160, "purple"), (172, "pink")):
        if h < top:
            return name
    return "red"


class BallIdentity:
    def __init__(self, max_balls: int = 11, match_distance: float = 25.0, min_separation: float = 8.0,
                 learn_frames: int = 15, seen_frames: int = 30) -> None:
        self.max_balls = max_balls
        self.match_distance = match_distance  # max LAB distance from a ball's learned color
        self.min_separation = min_separation  # learned colors must be at least this far apart
        self.learn_frames = learn_frames  # the learning conditions must hold this long
        self.seen_frames = seen_frames  # ~2 s: a rolling ball blurs and may not match for a while
        self.stay_bonus = 3.0  # matching prefers a ball's own last spot (balls stay put between shots)
        self.mouth_max_unseen = 150  # ~10 s: a ball unseen this long in a pocket mouth has dropped, even if it sat still
        self.reset()

    def reset(self) -> None:
        """Forget the learned colors (new rack: learn again once the balls are apart)."""
        self.colors: list[np.ndarray] = []
        self.names: list[str] = []
        self.last_seen: list[int] = []
        self.last_pos: list[tuple[float, float]] = []
        self.on_table: list[bool] = []
        self.potted_at: list[int | None] = []  # frame a pot was confirmed for this ball (None = not potted)
        self.last_step: list[float] = []  # smoothed px per frame between matches (0 = sitting still)
        self._streak = 0
        self._streak_count = -1
        self._new: dict | None = None  # an unmatched, new-looking ball waiting to be added
        self._same_spot_px = 24.0

    @property
    def ready(self) -> bool:
        return bool(self.colors)

    def try_learn(self, frame, balls: list, positions: list, ok: bool, frame_id: int) -> bool:
        """Learn one color per detected ball once `ok` (table still, every ball detected, none hidden) has held
        for learn_frames with the same ball count and all colors are clearly different."""
        colors = [ball_color(frame, b[:4]) for b in balls] if ok else []
        distinct = len(balls) >= 2 and all(c is not None for c in colors) and all(
            color_distance(colors[i], colors[j]) >= self.min_separation
            for i in range(len(colors)) for j in range(i + 1, len(colors)))
        if not (ok and distinct) or len(balls) != self._streak_count:
            self._streak, self._streak_count = (1, len(balls)) if ok and distinct else (0, -1)
            return False
        self._streak += 1
        if self._streak < self.learn_frames:
            return False
        self.colors = colors
        self.last_seen = [frame_id] * len(colors)
        self.last_pos = [(float(x), float(y)) for x, y in positions]
        self.on_table = [True] * len(colors)
        self.potted_at = [None] * len(colors)
        self.last_step = [0.0] * len(colors)
        self.names = self._unique_names([color_name(c) for c in colors])
        print(f"[IDENTITY] learned {len(colors)} balls at frame {frame_id}: {', '.join(self.names)}")
        return True

    @staticmethod
    def _unique_names(names: list) -> list:
        out = []
        for n in names:
            k = sum(1 for o in out if o.split("#")[0] == n)
            out.append(n if k == 0 else f"{n}#{k + 1}")
        return out

    def update(self, frame, balls: list, positions: list, frame_id: int, settled: bool = False,
               same_spot_px: float = 24.0) -> list:
        """Match this frame's detections to learned balls (each ball once, best first). The cost is the color
        distance, minus up to stay_bonus x 4 for a detection on the ball's own last spot, so two similar
        colors do not swap while the balls sit still.

        A ball missed when learning (e.g. hidden in a touching pair) is added later: an unmatched detection
        whose color is unlike every learned ball, sitting still on the same spot for learn_frames while settled.
        Returns the ball index per detection, or None."""
        if not self.ready:
            return [None] * len(balls)
        self._same_spot_px = same_spot_px
        colors = [ball_color(frame, b[:4]) for b in balls]
        pairs = []
        for i, c in enumerate(colors):
            if c is None:
                continue
            for j, ref in enumerate(self.colors):
                d = color_distance(c, ref)
                if d > self.match_distance:
                    continue
                away = np.hypot(positions[i][0] - self.last_pos[j][0], positions[i][1] - self.last_pos[j][1])
                pairs.append((d - self.stay_bonus * (4.0 - min(away / same_spot_px, 4.0)), i, j))
        pairs.sort()
        match: list = [None] * len(balls)
        used = set()
        for _cost, i, j in pairs:
            if match[i] is None and j not in used:
                match[i] = j
                used.add(j)
                new_pos = (float(positions[i][0]), float(positions[i][1]))
                gap = max(1, frame_id - self.last_seen[j])
                step = float(np.hypot(new_pos[0] - self.last_pos[j][0], new_pos[1] - self.last_pos[j][1])) / gap
                self.last_step[j] = 0.7 * self.last_step[j] + 0.3 * step  # one jittery box does not make it "rolling"
                self.last_seen[j] = frame_id
                self.last_pos[j] = new_pos
        self._maybe_add(colors, positions, match, settled, same_spot_px, frame_id)
        return match

    def _maybe_add(self, colors, positions, match, settled: bool, same_spot_px: float, frame_id: int) -> None:
        new = [i for i, (c, m) in enumerate(zip(colors, match)) if m is None and c is not None
               and min(color_distance(c, ref) for ref in self.colors) >= self.match_distance]
        if not settled or len(self.colors) >= self.max_balls or not new:
            self._new = None
            return
        i = new[0]
        c, pos = colors[i], (float(positions[i][0]), float(positions[i][1]))
        w = self._new
        if w and color_distance(c, w["color"]) < self.min_separation and \
                np.hypot(pos[0] - w["pos"][0], pos[1] - w["pos"][1]) < same_spot_px:
            w["frames"] += 1
        else:
            self._new = w = {"color": c, "pos": pos, "frames": 1}
        if w["frames"] < self.learn_frames:
            return
        self.colors.append(c)
        self.last_seen.append(frame_id)
        self.last_pos.append(pos)
        self.on_table.append(True)
        self.potted_at.append(None)
        self.last_step.append(0.0)
        self.names = self._unique_names([color_name(col) for col in self.colors])
        self._new = None
        print(f"[IDENTITY] added {self.names[-1]} at frame {frame_id} ({len(self.colors)} balls known)")

    @property
    def lost_a_known_ball(self) -> bool:
        """A ball learned and seen on the table is now gone without a confirmed pot (a pot was missed).
        False for balls never learned, e.g. hidden in a touching pair when the colors were learned."""
        return any(not on and p is None for on, p in zip(self.on_table, self.potted_at))

    def mark_potted(self, pos, frame_id: int, max_px: float) -> None:
        """A pot was confirmed at `pos`: the not-yet-potted ball last seen closest to it (within max_px) is off
        the table until it is matched again. It may already show as gone (it vanished before the confirm)."""
        best, best_d = None, max_px
        for j, (x, y) in enumerate(self.last_pos):
            d = float(np.hypot(pos[0] - x, pos[1] - y))
            if self.potted_at[j] is None and d <= best_d:
                best, best_d = j, d
        if best is not None:
            self.potted_at[best] = frame_id

    def count_on_table(self, frame_id: int, spot_is_bare, in_pocket_mouth) -> int:
        """Balls on the table: matched recently, or not seen but their last spot is still covered (hidden
        behind a player, or merged into a touching ball's box). Gone: a confirmed pot, a bare spot, a spot where
        another ball has been matched since (that one is what covers it), or a pocket mouth (a dark mouth never
        looks bare) - at once for a ball last seen rolling, after mouth_max_unseen for one that sat still."""
        still_px = self._same_spot_px / 4.0  # half a radius per frame (smoothed)
        explain_px = self._same_spot_px * 0.375  # 3/4 radius: a touching pair's merged box is about one radius off
        for j in range(len(self.colors)):
            recent = frame_id - self.last_seen[j] <= self.seen_frames
            pos = self.last_pos[j]
            taken = any(
                k != j and self.last_seen[k] > self.last_seen[j] and frame_id - self.last_seen[k] <= self.seen_frames
                and np.hypot(pos[0] - self.last_pos[k][0], pos[1] - self.last_pos[k][1]) < explain_px
                for k in range(len(self.colors)))
            if self.potted_at[j] is not None and self.last_seen[j] > self.potted_at[j]:
                self.potted_at[j] = None  # seen again: the pot was false
            if self.potted_at[j] is not None:
                now = False
            else:
                unseen = frame_id - self.last_seen[j]
                rolled_into_mouth = in_pocket_mouth(*pos) and (
                    self.last_step[j] > still_px or unseen > self.mouth_max_unseen)
                now = recent or (not taken and not rolled_into_mouth and not spot_is_bare(*pos))
            if now != self.on_table[j]:
                print(f"[IDENTITY] {self.names[j]} {'back on the table' if now else 'gone'} at frame {frame_id}")
                self.on_table[j] = now
        return sum(self.on_table)

    def swatches(self) -> list:
        """(BGR color, on table) per learned ball, for the HUD."""
        out = []
        for c, on in zip(self.colors, self.on_table):
            bgr = cv2.cvtColor(np.uint8([[np.clip(c, 0, 255)]]), cv2.COLOR_LAB2BGR)[0, 0]
            out.append((tuple(int(v) for v in bgr), on))
        return out
