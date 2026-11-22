"""Pass 2: find each rack's pots from a recording, with hindsight.

    python src/offline/analyze.py --record outputs/records/pool.jsonl [--truth groundtruth/pool.json]

Per rack (between two "balls racked" moments):
  1. The break: the first frame after the rack where the balls are spread (many detections at once).
  2. Segments: the tracker keeps one id per ball while it can follow it; each id's detections give a segment
     with a steady median color (a still ball keeps its id for minutes).
  3. Chains: the balls are the segments alive once the table is still after the break. A later segment
     continues a ball whose current segment has ended (the tracker lost it and gave it a new id): the ball lost
     right there moments ago, else the one of the closest color. Two balls of the same color seen at the same
     time can never be one chain, which keeps look-alike balls apart.
  4. The rack ends when re-racking starts: balls long gone come back.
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

SAME_SPOT = 24.0  # table px: two ball radii
SPREAD_COUNT = 10  # this many balls seen at once = the rack has been broken
SETTLE = 60  # video frames after the break before the balls are taken (still, spread)
MIN_SEGMENT = 5  # detections: shorter segments are blur or noise
HOP_COLOR = 15.0  # a detection this far from its segment's color so far is another ball
HOP_RUN = 3  # ... once this many come in a row
HOP_REF = 15  # the segment color so far: median of its last detections
JUMP_PX = 150  # table px between two recorded frames: no ball moves that fast, the id moved
LINK_COLOR = 20.0  # max color distance for a new segment to continue a ball
CONTINUE_GAP = 4  # video frames: a segment starting this soon after its own id ended carries the same ball on
CONTINUE_PX = 3 * SAME_SPOT  # ... from about where it ended (a jump means the id moved to another ball)
CONTINUE_COLOR = 50.0  # ... and with a color not this far off
NEAR_GAP = 60  # video frames: a new segment where a ball was lost this recently continues that ball
CUE_LIGHTNESS = 215  # median L above this = cue ball (never potted, comes back after a scratch)
RETURN_GAP = 200  # video frames (~7 s): gone this long, then back away from where it was = put back on the table
RETURNS_TO_END = 2  # this many returns within RETURN_WINDOW = re-racking
RETURN_WINDOW = 450
END_MARGIN = 30  # a ball seen this close to the rack end is still on the table


def find_rack_starts(frames: list) -> list:
    """Frames where the online pipeline saw the balls racked."""
    return [fr["f"] for fr in frames if any(e.startswith("[NEW RACK]") for e in fr["events"])]


def find_break(frames: list, start: int) -> int | None:
    for fr in frames:
        if fr["f"] > start and len(fr["balls"]) >= SPREAD_COUNT:
            return fr["f"]
    return None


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
            colors = [c for _, _, c, _ in part if c is not None]
            if len(colors) < MIN_SEGMENT:
                continue
            color = np.median(colors, axis=0)
            cue = sum(1 for o in part if o[3] and o[2] is not None)
            out.append({"id": tid, "t0": part[0][0], "t1": part[-1][0], "p0": part[0][1], "p1": part[-1][1],
                        "color": color, "n": len(colors), "cue": bool(color[0] > CUE_LIGHTNESS or cue > len(colors) / 2)})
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
    a ball lost moments ago right where it starts), else the free ball of the closest color within LINK_COLOR."""
    balls = [[s] for s in segs if s["t0"] <= at <= s["t1"]]
    for s in segs:
        if s["t0"] <= at <= s["t1"] or s["t1"] < at:
            continue
        free = [c for c in balls if c[-1]["t1"] < s["t0"] and c[0]["cue"] == s["cue"]]
        # the same tracker id carrying straight on (split only because its color drifted, e.g. blur to still)
        same = [c for c in free if c[-1]["id"] == s["id"] and s["t0"] - c[-1]["t1"] <= CONTINUE_GAP
                and np.hypot(s["p0"][0] - c[-1]["p1"][0], s["p0"][1] - c[-1]["p1"][1]) <= CONTINUE_PX
                and color_distance(c[-1]["color"], s["color"]) <= CONTINUE_COLOR]
        if same:
            same[0].append(s)
            continue
        # a ball lost a moment ago right where this segment starts (the tracker gave it a new id), even if its
        # color now looks like another ball's (e.g. a blue ball in the shadow of a rail looks black)
        here = [c for c in free if s["t0"] - c[-1]["t1"] <= NEAR_GAP
                and np.hypot(s["p0"][0] - c[-1]["p1"][0], s["p0"][1] - c[-1]["p1"][1]) <= SAME_SPOT
                and color_distance(c[-1]["color"], s["color"]) <= CONTINUE_COLOR]
        if here:
            min(here, key=lambda c: np.hypot(s["p0"][0] - c[-1]["p1"][0], s["p0"][1] - c[-1]["p1"][1])).append(s)
            continue
        near = [(color_distance(chain_color(c), s["color"]), c) for c in free]
        near = [(d, c) for d, c in near if d <= LINK_COLOR]
        if near:
            min(near, key=lambda dc: dc[0])[1].append(s)  # the free ball of the closest color
    return balls


def chain_color(chain: list) -> np.ndarray:
    """A ball's color: that of its longest segment (short ones right after the break are often blurred)."""
    return max(chain, key=lambda s: s["n"])["color"]


def find_rack_end(balls: list, stop: int) -> int:
    """First frame where RETURNS_TO_END object balls come back within RETURN_WINDOW: gone at least RETURN_GAP,
    then seen again away from where they were (a ball taken out of a pocket and put back for the next rack).
    `stop` if that never happens."""
    returns = []
    for c in balls:
        if c[0]["cue"]:
            continue
        for a, b in zip(c, c[1:]):
            if b["t0"] - a["t1"] >= RETURN_GAP and np.hypot(b["p0"][0] - a["p1"][0], b["p0"][1] - a["p1"][1]) >= SAME_SPOT:
                returns.append(b["t0"])
                break
    returns.sort()
    for k in range(len(returns) - RETURNS_TO_END + 1):
        if returns[k + RETURNS_TO_END - 1] - returns[k] <= RETURN_WINDOW:
            return returns[k]
    return stop


def analyze(frames: list) -> list:
    """Per rack: {"start", "break", "end", "balls", "pots": [{"frame", "pos", "color"}]}."""
    starts = find_rack_starts(frames)
    bounds = [frames[0]["f"]] + starts + [frames[-1]["f"] + 1]
    racks = []
    for k in range(len(bounds) - 1):
        start, stop = bounds[k], bounds[k + 1]
        brk = find_break(frames, start) if k > 0 else None
        if brk is not None and brk >= stop:
            brk = None
        at = (brk + SETTLE) if brk is not None else start
        balls = chains(segments(frames, start, stop), at)
        end = find_rack_end(balls, stop)
        pots = []
        for c in balls:
            if c[0]["cue"]:
                continue
            before = _until_put_back([s for s in c if s["t0"] < end], end)
            if before and before[-1]["t1"] < end - END_MARGIN:
                pots.append({"frame": before[-1]["t1"], "pos": before[-1]["p1"], "color": chain_color(c).tolist()})
        racks.append({"start": start, "break": brk, "end": end, "balls": len(balls),
                      "pots": sorted(pots, key=lambda p: p["frame"])})
    return racks


def _until_put_back(chain: list, end: int) -> list:
    """Drop what follows a long absence that ends just before the rack end: a potted ball put back on the table
    (even right next to its pocket) while re-racking starts, not a ball that was still in play."""
    for k in range(1, len(chain)):
        if chain[k]["t0"] - chain[k - 1]["t1"] >= RETURN_GAP and chain[k]["t0"] >= end - RETURN_WINDOW:
            return chain[:k]
    return chain


def predictions(racks: list) -> dict:
    return {"rack_starts": [r["start"] for r in racks[1:]], "pots": [p["frame"] for r in racks for p in r["pots"]]}


def main() -> None:
    a = argparse.ArgumentParser(description="Find racks and pots in a recording")
    a.add_argument("--record", required=True)
    a.add_argument("--truth", default=None)
    args = a.parse_args()
    _header, frames = load_record(args.record)
    racks = analyze(frames)
    for k, r in enumerate(racks, 1):
        print(f"rack {k}: start {r['start']} break {r['break']} ({r['balls']} balls) end {r['end']} "
              f"pots {[p['frame'] for p in r['pots']]}")
    if args.truth:
        with open(args.truth, encoding="utf-8") as f:
            print(format_report(score(json.load(f), predictions(racks))))


if __name__ == "__main__":
    main()
