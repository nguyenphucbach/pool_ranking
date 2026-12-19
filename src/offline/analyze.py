"""Pass 2: find each rack's pots from a recording, with hindsight.

    python src/offline/analyze.py --record outputs/records/pool.jsonl [--truth groundtruth/pool.json]

Per rack (from one break to the next):
  1. The break: the balls sat packed in a rack, then many of them are seen at once.
  2. Segments: the tracker keeps one id per ball while it can follow it; each id's detections give a segment
     with a steady median color (a still ball keeps its id for minutes).
  3. Chains: the balls are the segments alive once the table is still after the break. A later segment
     continues a ball whose current segment has ended (the tracker lost it and gave it a new id): the ball lost
     right there moments ago, else the one of the closest color. Two balls of the same color seen at the same
     time can never be one chain, which keeps look-alike balls apart.
  4. The rack ends when re-racking starts: near the moment the table held the fewest balls, balls long gone
     come back.
  5. A ball is potted when its chain ends before the rack ends; the pot frame is its last sighting.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from game.identity import color_distance  # noqa: E402
from offline.score import format_report, load_record, score  # noqa: E402

# Thresholds in video frames are not rescaled by frame rate: tuned on 30 and 60 fps videos alike, they work on both
# (rescaling them to either rate broke the other). SHORT_RACK alone is in seconds.
SAME_SPOT = 24.0  # table px: two ball radii
SPREAD_OUT = 4  # object balls seen away from the rack's cluster = the rack has been broken
BREAK_WINDOW = 60  # video frames after the cluster was last seen for the balls to roll out of it
CAMERA_GAP = 30  # video frames missing from a recording = the camera was away (another camera, a graphic)
RACK_MIN = 4  # object balls seen packed together = a rack (YOLO splits only some of a tight rack)
RACK_SPREAD = 130  # table px: the extent of a racked cluster
RACK_ASIDE = 1  # object balls seen away from a racked cluster that still leave it a rack
WEAK_MIN = 2  # object balls close together, and none elsewhere: a rack YOLO barely sees ...
WEAK_HOLD = 300  # ... once it sits there this many video frames (a player in front leaves a few balls seen a moment)
WEAK_LOOKBACK = 150  # ... even if seen as one ball for this long now and then
FEW = 2  # object balls seen at most while the camera is away or the rack is hidden (YOLO misses a tight rack)
AWAY_MAX = 3600  # video frames (1 min at 60 fps): the break may be off camera for this long after the rack is seen
AWAY_PART = 0.8  # ... the recording showing at most FEW balls in this share of the frames since (not a player in front)
RACK_HOLD = 30  # video frames the cluster must sit there
UNSEEN_HOLD = 600  # video frames with at most FEW object balls seen (the rack hidden by the referee racking) ...
HIDDEN_BLIP = 60  # video frames
UNSEEN_HOLD_S = 10  # ... or, with the video's fps, this many seconds (600 video frames at 60 fps, 300 at 30) ...
UNSEEN_SPREAD = 5  # ... then this many object balls seen apart: the hidden rack was broken ...
UNSEEN_WINDOW = 300  # ... within this many video frames of the first balls seen again (the referee steps away) ...
UNSEEN_STAY = 1200  # ... and over the next this many video frames no cluster seen and ...
UNSEEN_PART = 0.8  # ... more than FEW object balls seen in this share of the frames (not gathered again)
UNSEEN_GATHERED = 0.1  # share of those frames with a cluster seen that means the balls were gathered (a frame or two
#                        of balls still close together just after the break is no rack)
BREAK_LOOKBACK = 20  # video frames between the last clustered frame and the spread (blur at the break)
MIN_RACK_FRAMES = 1800  # video frames (1 min at 30 fps): no rack is shorter
SHORT_RACK = 80  # seconds: a break this soon followed by another was none (balls being gathered, a replay)
SETTLE = 60  # video frames after the break before the balls are taken (still, spread)
BREAK_SHOT = 300  # video frames after the break: a ball potted this soon dropped from the break shot
MIN_SEGMENT = 5  # detections: shorter segments are blur or noise
HOP_COLOR = 15.0  # a detection this far from its segment's color so far is another ball
HOP_RUN = 3  # ... once this many come in a row
HOP_REF = 15  # the segment color so far: median of its last detections
JUMP_PX = 150  # table px between two recorded frames: no ball moves that fast, the id moved
LINK_COLOR = 20.0  # max color distance for a new segment to continue a ball
LINK_PER_PX = 0.05  # color-distance units per table px from where a ball was last seen
OVERLAP = 6  # video frames a ball's new segment may start before its last one ends
CONTINUE_GAP = 12  # video frames: a segment starting this soon after its own id ended carries the same ball on
CONTINUE_PX = 3 * SAME_SPOT  # ... from about where it ended (a jump means the id moved to another ball)
CONTINUE_COLOR = 50.0  # ... and with a color not this far off
CARRY_SPEED = 10.0  # table px per video frame: a hidden ball keeping its id is seen again no further than this
NEW_BALL_WINDOW = 1800  # video frames (1 min at 30 fps): a steady, unknown ball this soon is one that was hidden
NEW_BALL_MIN = 30  # ... seen at least this many times
MAX_BALLS = 11  # 10-ball: 10 object balls and the cue ball
HERE_COLOR = 50.0  # ... and a color not this far from the ball's last segment
HERE_PER_PX = 0.5  # picking among balls lost right there: color distance + this per px
REVIVE_GAP = 90  # video frames (3 s at 30 fps): a ball unseen this long ...
REVIVE_MIN = 8  # ... comes back only with a segment of at least this many detections
NEAR_GAP = 60  # video frames: a new segment where a ball was lost this recently continues that ball
STILL_PX = SAME_SPOT / 2  # table px: a new segment this close to where a ball was lost continues it, however late
CUE_LIGHTNESS = 215  # median L above this = cue ball (never potted, comes back after a scratch)
CUE_CHROMA = 45.0  # ... and its color this close to grey (a, b around 128): a bright yellow ball (1, 9) is no cue ball
RETURN_GAP = 200  # video frames (~7 s at 30 fps): gone this long, then back away from where it was = put back on the table
RETURNS_TO_END = 2  # this many returns within RETURN_WINDOW = re-racking
RETURN_WINDOW = 450
RETURNS_NO_VALLEY = 4  # with no valley (the video ends while re-racking), this many returns end the rack
END_MARGIN = 30  # a ball seen this close to the rack end is still on the table
CUT_MARGIN = 300  # ... this close (10 s at 30 fps) when the video ends mid-rack: no re-rack to tell a pot from a ball hidden
EDGE_PX = 3 * SAME_SPOT  # a ball lost near the table edge and then seen in a jaw this close by
VALLEY_WINDOW = 150  # video frames: balls on the table ~ the most seen at once within this
VALLEY_RISE = 2  # balls: a re-rack brings at least this many back
END_NEAR_VALLEY = 1200  # video frames (40 s at 30 fps): re-racking starts this close to the valley ...
END_BEFORE_VALLEY = 2400  # ... or this far before it (the table left empty a while after balls were put back)
BURST_POTS = 3  # balls gone this many within BURST_S seconds (not on the break): no shots, hands clearing the table ...
BURST_S = 5  # ... the rack is over (won with balls left on it) and those balls are not pots
DUPLICATE_PX = 12  # table px: two detections this close are one ball boxed twice
COUNT_FROM_S, COUNT_TO_S = 6, 20  # seconds after the break: the balls have stopped, the next shot not yet played
COUNT_SHARE = 90  # percentile of the balls seen per frame then: the balls on the table (a player in front hides some)


def find_breaks(frames: list, fps: float | None = None) -> list:
    """Frames where a rack is broken: SPREAD_OUT object balls seen away from where the object balls sat in a tight
    cluster (at least RACK_MIN within RACK_SPREAD table px) for RACK_HOLD video frames, within BREAK_WINDOW of it, or
    right after the camera came back if it cut away from the racked table (a broadcast showing the break from above).
    The break is the first frame without the cluster.
    YOLO separates only some balls of a tight rack, so the cluster is never complete; a rack close to the camera
    may show all its balls, so many balls seen is not enough: they must have left the cluster.
    A broadcast often looks away (another camera, the player) from the rack to the broken balls, the recording
    going on with at most FEW object balls seen; the balls then seen spread out within AWAY_MAX are a break, at the
    frame they are seen again. A rack YOLO sees only WEAK_MIN balls of, with no ball elsewhere, must sit there
    WEAK_HOLD: the two kinds of rack are watched apart, and either one broken is a break. A rack never seen at all
    (the referee standing over it until the break) is broken when balls spread out after a long empty table.
    With the video's fps, a break followed by another within SHORT_RACK seconds is dropped: the balls were racked
    again at once, so the first was balls gathered for the rack, or a replay shown after the camera looked away."""
    seen = set(_breaks_of(frames, False, RACK_HOLD)) | set(_breaks_of(frames, True, WEAK_HOLD))
    # a break of a rack seen racked is the surer one: an unseen rack's break only where none of those is near
    hold = round(UNSEEN_HOLD_S * fps) if fps else UNSEEN_HOLD
    found = sorted(seen | {b for b in _breaks_unseen(frames, hold) if all(abs(b - s) >= MIN_RACK_FRAMES for s in seen)})
    breaks = []
    for b in found:  # the same break seen by both: the first
        if not breaks or b - breaks[-1] >= MIN_RACK_FRAMES:
            breaks.append(b)
    if fps:
        breaks = [b for b, n in zip(breaks, breaks[1:] + [None]) if n is None or n - b >= SHORT_RACK * fps]
    return breaks


def _breaks_of(frames: list, weak: bool, hold: int) -> list:
    """find_breaks for one kind of rack (_cluster(weak)), held at least `hold` video frames."""
    breaks, held_since, last_cluster, center, prev, broke_at, cut = [], None, None, None, None, None, False
    back_at = None  # since the cluster was last seen: the first frame of the run of frames with more than FEW balls
    after = few = 0  # frames since the cluster was last seen, and those with at most FEW object balls
    away_part = 0.0  # the share of them away when the balls were seen again
    for fr in frames:
        f = fr["f"]
        if prev is not None and prev == last_cluster:
            broke_at = f  # the first frame without the cluster: the break, if the balls then roll out of it
            cut = f - prev > CAMERA_GAP
            back_at = None
        if last_cluster is not None and f > last_cluster:
            after += 1
            if sum(1 for b in fr["balls"] if b[6] != "cueball") <= FEW:
                few += 1
                back_at = None  # (a few balls seen a moment while away: not back yet)
            elif back_at is None:
                back_at, away_part = f, few / after  # (the frame itself is not away: after - 1 of them could be)
        away = back_at is not None and back_at - last_cluster > BREAK_WINDOW and back_at - last_cluster <= AWAY_MAX \
            and f - back_at <= BREAK_WINDOW and away_part >= AWAY_PART \
            and _cluster(fr, weak) is None  # (back to the table racked again elsewhere: a rack, not its break)
        if last_cluster is not None and (f - last_cluster <= BREAK_WINDOW or cut and f == broke_at or away) \
                and held_since is not None and last_cluster - held_since >= hold \
                and _spread_out(fr, center) >= SPREAD_OUT \
                and (not breaks or (back_at if away else broke_at) - breaks[-1] >= MIN_RACK_FRAMES):
            breaks.append(back_at if away else broke_at)
            held_since = last_cluster = back_at = None
        else:
            c = _cluster(fr, weak)
            if c is not None:
                after = few = 0
                lookback = WEAK_LOOKBACK if weak else BREAK_LOOKBACK
                held_since = f if held_since is None or f - last_cluster > lookback else held_since
                last_cluster, center = f, c
        prev = f
    return breaks


def _breaks_unseen(frames: list, hold: int = UNSEEN_HOLD) -> list:
    """Breaks of a rack never seen racked (the referee stands over it while racking): at most FEW object balls seen
    for hold (UNSEEN_HOLD) to AWAY_MAX video frames, then within BREAK_WINDOW at least UNSEEN_SPREAD object balls, not in a cluster.
    The break is the first frame with more than FEW balls. Balls laid out to be racked are no break: they are racked
    in sight (a cluster in more than UNSEEN_GATHERED of the frames) or gathered out of sight again soon after, while
    broken balls stay spread on the table for UNSEEN_STAY video frames."""
    counts = [(fr["f"], sum(1 for b in fr["balls"] if b[6] != "cueball"), fr) for fr in frames]
    breaks, few_since, back_at = [], None, None
    for k, (f, n, fr) in enumerate(counts):
        if n <= FEW:
            if few_since is None:
                few_since = f
            if back_at is not None and f - back_at > UNSEEN_WINDOW:
                back_at = None  # (within UNSEEN_WINDOW: a frame or two with the balls missed just after the break)
            continue
        if few_since is not None:
            if f - few_since >= hold:  # (a shorter run keeps the break being looked at)
                back_at = f if f - few_since <= AWAY_MAX else None  # (longer: see _breaks_of)
            few_since = None
        if back_at is not None and f - back_at > UNSEEN_WINDOW:
            back_at = None
        if back_at is not None and n >= UNSEEN_SPREAD and _cluster(fr) is None:
            after = [(n2, fr2) for f2, n2, fr2 in counts[k:] if f2 - f <= UNSEEN_STAY]
            if sum(n2 > FEW for n2, _ in after) >= UNSEEN_PART * len(after) \
                    and sum(_cluster(fr2) is not None for _, fr2 in after) <= UNSEEN_GATHERED * len(after):
                breaks.append(back_at)
            back_at = None
    return breaks


def _hidden_since(frames: list, brk: int) -> int | None:
    """Where the run of frames with at most FEW object balls seen that ends just before the break `brk` began (the
    rack hidden until the break), if it lasted UNSEEN_HOLD; else None."""
    since, more_since = None, None
    for fr in reversed([fr for fr in frames if fr["f"] < brk]):
        if sum(1 for b in fr["balls"] if b[6] != "cueball") <= FEW:
            since, more_since = fr["f"], None
        elif more_since is None:
            more_since = fr["f"]
        elif more_since - fr["f"] > HIDDEN_BLIP:
            break
    return since if since is not None and brk - since >= UNSEEN_HOLD else None


def _cluster(fr: dict, weak: bool = False):
    """Center of the object balls if they sit in a tight cluster (a rack), else None. One ball elsewhere (left on
    a rail, carried to the rack, the cue ball taken for an object ball) does not undo the rack. With weak, WEAK_MIN
    object balls close together and none elsewhere count too (YOLO may see only 2 or 3 balls of a tight rack)."""
    pts = np.array([(b[0], b[1]) for b in fr["balls"] if b[6] != "cueball"], float)

    def tight(p):
        return len(p) and np.hypot(*np.ptp(p, axis=0)) <= RACK_SPREAD

    if len(pts) >= RACK_MIN and tight(pts) or weak and len(pts) >= WEAK_MIN and tight(pts):
        return tuple(pts.mean(axis=0))
    for _ in range(RACK_ASIDE):  # leave out the ball furthest from the others' middle
        if len(pts) <= RACK_MIN:
            break
        pts = np.delete(pts, np.argmax(np.hypot(*(pts - np.median(pts, axis=0)).T)), axis=0)
        if tight(pts):
            return tuple(pts.mean(axis=0))
    return None


def _spread_out(fr: dict, center) -> int:
    """Object balls seen further than RACK_SPREAD from a cluster's center."""
    return sum(1 for b in fr["balls"] if b[6] != "cueball" and np.hypot(b[0] - center[0], b[1] - center[1]) > RACK_SPREAD)


def _rerack_off_camera(frames: list, start: int, stop: int) -> int | None:
    """Where the camera cut away for good before the next rack: the last cut in [start, stop) after which the table
    is seen racked (the re-rack happened off camera). None if there is no such cut."""
    found, prev = None, None
    for fr in frames:
        if not start <= fr["f"] < stop:
            continue
        if prev is not None and fr["f"] - prev > CAMERA_GAP and _cluster(fr) is not None:
            found = prev + 1
        prev = fr["f"]
    return found


def segments(frames: list, start: int, stop: int) -> list:
    """Segments over [start, stop): {"id", "t0", "t1", "p0", "p1", "color", "n", "cue"}, one per tracker id, split
    where the id hops onto a ball of another color (HOP_RUN detections in a row far from the color so far).
    Colors come from the detection at the track's position (coasted frames have none)."""
    obs: dict = {}  # track id -> [(frame, pos, color or None, labelled cue ball)]
    for fr in frames:
        if not start <= fr["f"] < stop:
            continue
        at = {(round(b[0]), round(b[1])): b for b in fr["balls"]}
        for tid, x, y, label in fr["tracks"]:
            b = at.get((round(x), round(y)))
            color = None if b is None or b[8] is None else np.array(b[8:11], np.float32)
            obs.setdefault(tid, []).append((fr["f"], (float(x), float(y)), color, label == "cueball"))
    out = []
    for tid, seq in obs.items():
        for part in _split_hops(seq):
            while part and part[-1][2] is None:
                part = part[:-1]  # the tracker's guesses after its last detection (it coasts on through a camera cut)
            colors = [c for _, _, c, _ in part if c is not None]
            if len(colors) < MIN_SEGMENT:
                continue
            color = np.median(colors, axis=0)
            cue = sum(1 for o in part if o[3] and o[2] is not None)
            out.append({"id": tid, "t0": part[0][0], "t1": part[-1][0], "p0": part[0][1], "p1": part[-1][1],
                        "color": color, "n": len(colors),
                        "cue": bool((color[0] > CUE_LIGHTNESS or cue > len(colors) / 2)
                                    and np.hypot(color[1] - 128, color[2] - 128) <= CUE_CHROMA)})
    return sorted(out, key=lambda s: s["t0"])


def _split_hops(seq: list) -> list:
    """Split one track's observations where the id moved onto another ball: a jump no ball can make between two
    recorded frames, or HOP_RUN colored detections in a row far from the color so far."""
    parts, cur, odd_at = [], [], None  # odd_at: index in cur of the first of the current run of odd colors
    for o in seq:
        if cur and np.hypot(o[1][0] - cur[-1][1][0], o[1][1] - cur[-1][1][1]) > JUMP_PX:
            parts.append(cur)
            cur, odd_at = [], None
        cur.append(o)
        if o[2] is None:
            continue
        ref = [c for _, _, c, _ in cur[:odd_at if odd_at is not None else -1] if c is not None][-HOP_REF:]
        if len(ref) < MIN_SEGMENT or color_distance(np.median(ref, axis=0), o[2]) <= HOP_COLOR:
            odd_at = None
            continue
        if odd_at is None:
            odd_at = len(cur) - 1
        if sum(1 for x in cur[odd_at:] if x[2] is not None) >= HOP_RUN:
            parts.append(cur[:odd_at])
            cur, odd_at = cur[odd_at:], None
    parts.append(cur)
    return [p for p in parts if p]


def chains(segs: list, at: int) -> list:
    """Link segments into balls: [[segment, ...], ...]. The balls are the segments alive at frame `at`. Each later
    segment continues a free ball (its current segment has ended), first by continuity (its own id carrying on, or
    a ball lost moments ago right where it starts), else the free ball of the closest color within LINK_COLOR. A
    steady segment that fits no ball soon after `at` is a ball that was hidden then, and becomes a ball of its own."""
    balls = [[s] for s in segs if s["t0"] <= at <= s["t1"]]
    for s in segs:
        if s["t0"] <= at <= s["t1"] or s["t1"] < at:
            continue
        # (the tracker may give a ball its new id a frame or two before the old one lets go: OVERLAP)
        free = [c for c in balls if c[-1]["t1"] < s["t0"] + OVERLAP and c[0]["cue"] == s["cue"]]
        # the same tracker id carrying on: split only because its color drifted (e.g. blur to still), or hidden a
        # moment and seen again further on, at a speed a ball can roll
        same = [c for c in free if c[-1]["id"] == s["id"] and _carries_on(c[-1], s)
                and color_distance(c[-1]["color"], s["color"]) <= CONTINUE_COLOR]
        # a ball lost a moment ago right where this segment starts (the tracker gave it a new id), even if its
        # color now looks like another ball's (e.g. a blue ball in the shadow of a rail looks black)
        # (or right after it was lost, a little further on: two balls that collide get their ids swapped)
        # (or in the color it had earlier: a ball touching the cue ball is one box of both, its color a mix)
        here = [c for c in free if _closest_color(c, s["color"]) <= HERE_COLOR
                and (_near(c[-1], s, SAME_SPOT, NEAR_GAP) or _near(c[-1], s, CONTINUE_PX, CONTINUE_GAP)
                     or _near(c[-1], s, STILL_PX, s["t0"]))]
        # (or seen again, however much later, right where it was left: a ball standing still while a player stood
        # in front of it, its color changed by the light around the player)
        # the closest in color and place wins: after a collision the id carrying on may be the other ball's
        close = same + [c for c in here if not any(c is x for x in same)]
        if close:
            min(close, key=lambda c: _closest_color(c, s["color"]) + HERE_PER_PX * np.hypot(
                s["p0"][0] - c[-1]["p1"][0], s["p0"][1] - c[-1]["p1"][1])).append(s)
            continue
        if s["n"] < REVIVE_MIN:
            free = [c for c in free if s["t0"] - c[-1]["t1"] < REVIVE_GAP]  # noise does not bring a ball back
        near = [(color_distance(chain_color(c), s["color"]), c) for c in free]
        near = [(d, c) for d, c in near if d <= LINK_COLOR]
        if near:
            # the free ball of the closest color, counting the distance from where it was last seen
            min(near, key=lambda dc: dc[0] + LINK_PER_PX * np.hypot(dc[1][-1]["p1"][0] - s["p0"][0],
                                                                   dc[1][-1]["p1"][1] - s["p0"][1]))[1].append(s)
        elif own := [c for c in free if c[-1]["id"] == s["id"] and _carries_on(c[-1], s)]:
            # its own id carrying on in a color no ball has: the same ball turning another side up (a striped ball
            # rolling), not a ball that was hidden (an id hopping onto another ball matches that ball above)
            own[0].append(s)
        elif cue := [c for c in balls if c[0]["cue"] and color_distance(chain_color(c), s["color"]) <= LINK_COLOR]:
            cue[0].append(s)  # the cue ball labelled an object ball (e.g. resting against one): not a ball of its own
        elif s["t0"] - at <= NEW_BALL_WINDOW and s["n"] >= NEW_BALL_MIN and len(balls) < MAX_BALLS:
            balls.append([s])  # a ball hidden (behind a player, in a cluster) when the balls were taken
    return balls


def _closest_color(chain: list, color: np.ndarray) -> float:
    """Color distance from `color` to the closest of a ball's segments."""
    return min(color_distance(s["color"], color) for s in chain)


def _carries_on(a: dict, b: dict) -> bool:
    """Segment b, of the same tracker id, can be the same ball as a: right after it from about where it ended (an
    id that jumps at once moved to another ball), or, once lost for a while (hidden), within NEAR_GAP frames from
    no further than a ball rolls in that time."""
    gap = b["t0"] - a["t1"]
    px = np.hypot(b["p0"][0] - a["p1"][0], b["p0"][1] - a["p1"][1])
    if 0 < gap <= CONTINUE_GAP:
        return px <= CONTINUE_PX
    return CONTINUE_GAP < gap <= NEAR_GAP and px <= CARRY_SPEED * gap


def _near(a: dict, b: dict, px: float, gap: int) -> bool:
    """Segment b starts within `gap` frames after a ends and within `px` of where a ended."""
    return 0 < b["t0"] - a["t1"] <= gap and np.hypot(b["p0"][0] - a["p1"][0], b["p0"][1] - a["p1"][1]) <= px


def chain_color(chain: list) -> np.ndarray:
    """A ball's color: that of its longest segment (short ones right after the break are often blurred)."""
    return max(chain, key=lambda s: s["n"])["color"]


def find_valley(frames: list) -> int | None:
    """When the table held the fewest balls: during a rack balls only leave, while re-racking they come back. The
    balls seen (most at once within VALLEY_WINDOW, so a player in front does not count) are fit as falling, then
    rising; the turn is the valley. None when they never rise by VALLEY_RISE (the video ends mid-rack).
    Frames with no ball at all are left out: the cue ball is always on the table, so the table was hidden (the
    referee standing over the rack), not emptied."""
    frames = [fr for fr in frames if fr["balls"]]
    if not frames:
        return None
    f = np.array([fr["f"] for fr in frames])
    n = np.array([len(fr["balls"]) for fr in frames], float)
    half = max(1, int(VALLEY_WINDOW / max(1.0, float(np.median(np.diff(f))) if len(f) > 1 else 1.0)))
    padded = np.pad(n, half, constant_values=0)
    seen = np.lib.stride_tricks.sliding_window_view(padded, 2 * half + 1).max(axis=1)
    down = _falling_fit_errors(seen)
    up = _falling_fit_errors(seen[::-1])[::-1]  # rising fit of the rest = falling fit read backwards
    total = [down[i] + (up[i + 1] if i + 1 < len(seen) else 0.0) for i in range(len(seen))]
    total = np.array(total)
    i = int(np.flatnonzero(total <= total.min() + 1e-6)[-1])  # a flat bottom ends when the re-rack starts
    return int(f[i]) if seen[i:].max() - seen[i] >= VALLEY_RISE else None


def _falling_fit_errors(x) -> list:
    """Squared error of the best non-increasing fit to x[:i + 1], for every i (pool-adjacent violators)."""
    blocks, out, total = [], [], 0.0  # blocks: [sum, sum of squares, count]; total: their summed error

    def err(b):
        return b[1] - b[0] * b[0] / b[2]

    for v in x:
        blocks.append([v, v * v, 1])
        while len(blocks) > 1 and blocks[-2][0] / blocks[-2][2] < blocks[-1][0] / blocks[-1][2]:
            b = blocks.pop()
            total -= err(b) + err(blocks[-1])
            for j in range(3):
                blocks[-1][j] += b[j]
            total += err(blocks[-1])
        out.append(total)
    return out


def find_rack_end(balls: list, stop: int, valley: int | None, at: int | None = None) -> int:
    """First frame, near the valley, where RETURNS_TO_END object balls come back within RETURN_WINDOW: gone at
    least RETURN_GAP, then seen again away from where they were (taken out of a pocket and put back for the next
    rack; a ball hanging in a pocket jaw is seen again right where it was, then carried off). A ball first seen
    well after `at` (when chains() took the balls; RETURN_GAP) near the valley comes back too: it was potted before the video
    started. Returns far from the valley are balls the tracker lost and found again. VALLEY_WINDOW after the valley
    if no ball comes back near it. With no valley (the video ends while re-racking, so the balls never rise back),
    RETURNS_NO_VALLEY returns anywhere within RETURN_WINDOW end the rack; `stop` if they never do."""
    need = RETURNS_TO_END if valley is not None else RETURNS_NO_VALLEY
    returns = []
    for c in balls:
        if c[0]["cue"]:
            continue
        if valley is not None and at is not None and c[0]["t0"] > at + RETURN_GAP \
                and -END_BEFORE_VALLEY <= c[0]["t0"] - valley <= END_NEAR_VALLEY:
            returns.append(c[0]["t0"])  # first seen only now: a ball potted before the video started, put back
            continue
        for a, b in zip(c, c[1:]):
            if b["t0"] - a["t1"] >= RETURN_GAP \
                    and (valley is None or -END_BEFORE_VALLEY <= b["t0"] - valley <= END_NEAR_VALLEY) \
                    and max(np.hypot(p[0] - a["p1"][0], p[1] - a["p1"][1]) for p in (b["p0"], b["p1"])) >= SAME_SPOT:
                returns.append(b["t0"])
                break
    returns.sort()
    for k in range(len(returns) - need + 1):
        if returns[k + need - 1] - returns[k] <= RETURN_WINDOW:
            return returns[k]
    if valley is None:
        return stop
    # the valley is read from the most balls seen within VALLEY_WINDOW, so the last ball's pot (the 9 dropping right
    # before re-racking) hides in it: the re-rack starts up to VALLEY_WINDOW after
    return min(valley + VALLEY_WINDOW, stop - 1)


def analyze(frames: list, rack_balls: int | None = None, fps: float | None = None) -> list:
    """Per rack: {"start", "break", "end", "balls", "pots": [{"frame", "pos", "color", "on_break"}]}.
    A pot within BREAK_SHOT of the break is the break's result (on_break). With rack_balls, the object balls of a
    full rack (9 for 9-ball, 10 for 10-ball), balls never seen after the break (potted on a break shown from
    another camera) are counted as potted on the break too. fps: the video's (see find_breaks)."""
    breaks = find_breaks(frames, fps)
    # the video starts mid-rack: what comes before the first break is a rack of its own, unless it is too short to
    # be one (the video starts while the balls are being racked: balls picked up then are not pots)
    lead = [] if breaks and breaks[0] - frames[0]["f"] < MIN_RACK_FRAMES else [frames[0]["f"]]
    bounds = lead + breaks + [frames[-1]["f"] + 1]
    racks = []
    for k in range(len(bounds) - 1):
        start, stop = bounds[k], bounds[k + 1]
        brk = start if start in breaks else None
        at = (brk + SETTLE) if brk is not None else start
        balls = chains(segments(frames, start, stop), at)
        valley = find_valley([fr for fr in frames if start <= fr["f"] < stop])
        hidden = _hidden_since(frames, stop) if stop in breaks else None
        if valley is not None and hidden is not None and hidden < valley:
            valley = hidden  # the table left looking empty while the referee hid the rack: re-racked by then
        end = find_rack_end(balls, stop, valley, at)
        off = _rerack_off_camera(frames, start, stop) if stop in breaks else None
        if off is not None and off < end:
            end = off  # the camera cut away and came back to the next rack already racked
        margin = END_MARGIN if valley is not None else CUT_MARGIN
        pots = []
        edges = [fr for fr in frames if start <= fr["f"] < end and fr.get("edge")]
        for c in balls:
            if c[0]["cue"]:
                continue
            before = _until_put_back([s for s in c if s["t0"] < end], end)
            if not before:
                continue
            last = _still_at_edge(before[-1], edges)
            if last < end - margin:
                pots.append({"frame": last, "pos": before[-1]["p1"], "color": chain_color(c).tolist(),
                             "on_break": brk is not None and last - brk <= BREAK_SHOT})
        if brk is not None and rack_balls:
            unseen = rack_balls - sum(1 for c in balls if not c[0]["cue"])
            pots += [{"frame": brk, "pos": None, "color": None, "on_break": True} for _ in range(max(0, unseen))]
        if brk is not None and rack_balls:
            pots = _break_pots_by_count(frames, brk, pots, rack_balls, fps or 30)
        play = sorted(p["frame"] for p in pots if not p["on_break"])
        window = BURST_S * (fps or 30)
        cleared = next((play[i] for i in range(len(play) - BURST_POTS + 1)
                        if play[i + BURST_POTS - 1] - play[i] <= window), None)
        if cleared is not None:
            pots = [p for p in pots if p["on_break"] or p["frame"] < cleared]
            end = min(end, cleared)
        if brk is None and not pots and k + 1 < len(bounds) - 1:
            continue  # before the first break with nothing potted: the video starts while the balls are racked
        racks.append({"start": start, "break": brk, "end": end, "balls": len(balls),
                      "pots": sorted(pots, key=lambda p: p["frame"])})
    return racks


def _on_table(fr: dict) -> int:
    """Balls seen in a frame, a ball boxed twice counted once."""
    seen = []
    for b in fr["balls"]:
        if all(np.hypot(b[0] - x, b[1] - y) > DUPLICATE_PX for x, y in seen):
            seen.append((b[0], b[1]))
    return len(seen)


def _break_pots_by_count(frames: list, brk: int, pots: list, rack_balls: int, fps: float) -> list:
    """Balls potted on the break = a full rack and the cue ball, less the balls on the table once they have stopped
    (before the next shot's pot). The pots seen on the break are kept up to that many, the rest get the break's
    frame. Unchanged when the table is seen too little then."""
    play = [p["frame"] for p in pots if not p["on_break"]]
    hi = min([brk + COUNT_TO_S * fps] + [f - fps for f in play])
    n = [_on_table(fr) for fr in frames if brk + COUNT_FROM_S * fps <= fr["f"] <= hi]
    if len(n) < 10:
        return pots
    want = max(0, rack_balls + 1 - int(round(np.percentile(n, COUNT_SHARE))))
    seen = [p for p in pots if p["on_break"] and p["pos"] is not None][:want]
    unseen = [{"frame": brk, "pos": None, "color": None, "on_break": True} for _ in range(want - len(seen))]
    return seen + unseen + [p for p in pots if not p["on_break"]]


def _still_at_edge(seg: dict, edges: list) -> int:
    """Last frame the ball of `seg` is seen: past the segment's end while a detection the pipeline dropped for
    sitting at the table edge (a ball hanging in a pocket jaw) stays where the segment ended, in its color."""
    last, at, reach = seg["t1"], seg["p1"], EDGE_PX  # it may roll a little further into the jaw first
    for fr in edges:
        if fr["f"] <= last:
            continue
        if fr["f"] - last > NEAR_GAP:
            break
        hit = [b for b in fr["edge"] if b[8] is not None and np.hypot(b[0] - at[0], b[1] - at[1]) <= reach
               and color_distance(np.array(b[8:11], np.float32), seg["color"]) <= HERE_COLOR]
        if hit:
            last, at, reach = fr["f"], (hit[0][0], hit[0][1]), SAME_SPOT
    return last


def _until_put_back(chain: list, end: int) -> list:
    """Drop what follows a long absence that ends just before the rack end: a potted ball put back on the table
    (even right next to its pocket) while re-racking starts, not a ball that was still in play."""
    for k in range(1, len(chain)):
        if chain[k]["t0"] - chain[k - 1]["t1"] >= RETURN_GAP and chain[k]["t0"] >= end - RETURN_WINDOW:
            return chain[:k]
    return chain


def predictions(racks: list) -> dict:
    return {"rack_starts": [r["break"] for r in racks if r["break"] is not None],
            "pots": [p["frame"] for r in racks for p in r["pots"] if not p["on_break"]],
            "break_pots": [p["frame"] for r in racks for p in r["pots"] if p["on_break"]]}


def main() -> None:
    a = argparse.ArgumentParser(description="Find racks and pots in a recording")
    a.add_argument("--record", required=True)
    a.add_argument("--truth", default=None)
    a.add_argument("--balls", type=int, default=None, help="object balls in a full rack (9 for 9-ball, 10 for 10-ball)")
    args = a.parse_args()
    header, frames = load_record(args.record)
    racks = analyze(frames, args.balls, header.get("fps"))
    for k, r in enumerate(racks, 1):
        print(f"rack {k}: start {r['start']} break {r['break']} ({r['balls']} balls) end {r['end']} "
              f"on break {[p['frame'] for p in r['pots'] if p['on_break']]} "
              f"pots {[p['frame'] for p in r['pots'] if not p['on_break']]}")
    if args.truth:
        with open(args.truth, encoding="utf-8") as f:
            print(format_report(score(json.load(f), predictions(racks))))


if __name__ == "__main__":
    main()
