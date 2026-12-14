"""Shots, innings, misses and fouls of each rack, from a recording and the racks of analyze().

A shot is a move of the cue ball: only a cue strikes it. Its pots are the rack's pots between this shot and the
next. A turn goes on while a shot pots a ball and the cue ball stays on the table; otherwise it ends: a miss (a
safety counts as one for now) or a foul (the cue ball potted). Who shot is not seen here: innings alternate, and
are named from the pots' "by" where players.attribute() set it.
"""
import numpy as np

MOVE_PX = 20.0  # table px the cue ball travels within MOVE_LOOK: a shot (a still ball jitters a few px)
MOVE_LOOK = 16  # video frames
SHOT_GAP = 30  # video frames without a move end the shot's run
AWAY_PX = 2 * MOVE_PX  # table px off where the cue ball sat: away from its spot
AWAY_MIN = 3  # sightings away: fewer, and then back on its spot, is no shot
SHOT_MERGE = 90  # video frames: the cue ball moving again this soon after a run is the same shot (no time to aim)
SCRATCH_GONE = 60  # video frames the cue ball stays unseen after a shot: it was potted
POCKETS = [(x, y) for x in (0, 500, 1000) for y in (0, 500)]  # table space 1000 x 500
POCKET_PX = 80  # the cue ball last seen this close to a pocket before it went unseen
HIDDEN_PX = 100  # ... and seen again this close to where it went unseen: hidden, not potted
REST = 30  # video frames the cue ball stays within REST_PX: at rest, so the next move is a new shot (one move seen
REST_PX = 6  # as two, a slow roll or the ball lost for a moment, never rests in between)


def cue_positions(frames: list, start: int, stop: int) -> list:
    """[(frame, (x, y) or None)] over [start, stop): the cue ball when exactly one detection is labelled so."""
    out = []
    for fr in frames:
        if start <= fr["f"] < stop:
            cues = [b for b in fr["balls"] if b[6] == "cueball"]
            out.append((fr["f"], (cues[0][0], cues[0][1]) if len(cues) == 1 else None))
    return out


def find_shots(cue: list) -> list:
    """Cue ball moves: [{"t0", "t1", "p0", "p1", "hidden", "away"}], p0 where it sat before, p1 where it was last seen
    moving, away how many sightings were off its spot. A ball seen again elsewhere after a long absence is "hidden": shot
    while the player stood in front of it, or put back by hand after a foul (rack_shots() tells them apart)."""
    shots, run = [], None
    seen = [(f, p) for f, p in cue if p is not None]
    for i, (f, p) in enumerate(seen):
        # seen MOVE_LOOK to 2 MOVE_LOOK ago; else the last sighting, longer ago (hidden)
        back = next(((g, q) for g, q in reversed(seen[max(0, i - 40):i]) if MOVE_LOOK <= f - g <= 2 * MOVE_LOOK),
                    None)
        hidden = back is None and i > 0 and f - seen[i - 1][0] > 2 * MOVE_LOOK
        if hidden:
            back = seen[i - 1]
        moved = back is not None and np.hypot(p[0] - back[1][0], p[1] - back[1][1]) > MOVE_PX
        if hidden and run is not None and run["t1"] == back[0] and not _near_pocket(back[1]):
            run["t1"], run["p1"] = f, p  # it was still rolling when hidden (not into a pocket): the same shot
            run["away"] += _dist(p, run["p0"]) > AWAY_PX
            continue
        if run is not None and f - run["t1"] > SHOT_GAP:
            shots.append(run)
            run = None
        if moved:
            if run is None:
                run = {"t0": back[0], "t1": f, "p0": back[1], "p1": p, "hidden": hidden,
                       "away": int(_dist(p, back[1]) > AWAY_PX)}
            else:
                run["t1"], run["p1"] = f, p
                run["away"] += _dist(p, run["p0"]) > AWAY_PX
    if run is not None:
        shots.append(run)
    merged = []
    for s in shots:
        prev = merged[-1] if merged else None
        between = [(f, p) for f, p in seen if prev is not None and prev["t1"] < f <= s["t0"]]
        if between and _dist(between[-1][1], prev["p1"]) > REST_PX and not _rested(between):
            prev["t1"], prev["p1"] = s["t1"], s["p1"]  # still rolling (slowly, or lost for a moment): the same shot
            prev["away"] += s["away"]
            continue
        if prev is not None and s["t0"] - prev["t1"] <= SHOT_MERGE:
            if not s["hidden"]:
                prev["t1"], prev["p1"] = s["t1"], s["p1"]  # still the same shot: no time to aim another
                prev["away"] += s["away"]
                continue
            if prev["hidden"] and _dist(s["p1"], prev["p0"]) <= MOVE_PX:
                merged.pop()  # seen elsewhere for a moment, then back where it sat: something else (a white glove)
                continue
        merged.append(s)
    # seen away from its spot only a moment, then back on it: never shot (touched, a ball beside it taking its
    # label, a glove); a shot rolls on, or (hidden) stays where it went
    out = []
    for s in merged:
        nxt = next((q for g, q in seen if g > s["t1"]), None)
        if not (s["away"] < AWAY_MIN and nxt is not None and _dist(nxt, s["p0"]) <= MOVE_PX):
            out.append(s)
    return out


def _dist(p, q) -> float:
    return float(np.hypot(p[0] - q[0], p[1] - q[1]))


def _rested(seen: list) -> bool:
    """The sightings [(frame, pos)] stay within REST_PX of one of them for REST frames."""
    for i, (f, p) in enumerate(seen):
        for g, q in seen[i + 1:]:
            if _dist(p, q) > REST_PX:
                break
            if g - f >= REST:
                return True
    return False


def _scratched(shot: dict, cue: list, until: int) -> bool:
    """The cue ball went unseen for SCRATCH_GONE after the shot, last seen near a pocket, and is not seen again
    right there (a player standing in front of it hid it)."""
    after = [(f, p) for f, p in cue if shot["t1"] < f and p is not None]
    gone = (after[0][0] if after and after[0][0] < until else until) - shot["t1"]
    back = after[0][1] if after else None
    hidden = back is not None and np.hypot(back[0] - shot["p1"][0], back[1] - shot["p1"][1]) <= HIDDEN_PX
    return gone >= SCRATCH_GONE and _near_pocket(shot["p1"]) and not hidden


def _near_pocket(p) -> bool:
    return bool(min(np.hypot(p[0] - x, p[1] - y) for x, y in POCKETS) <= POCKET_PX)


def _layout(frames: list, f: int) -> list:
    """Balls on the table at the last recorded frame before f: [[x, y, L, a, b, is cue ball]]."""
    fr = max((x for x in frames if x["f"] < f), key=lambda x: x["f"], default=None)
    if fr is None:
        return []
    return [[round(b[0]), round(b[1]), *[None if v is None else round(v) for v in b[8:11]], b[6] == "cueball"]
            for b in fr["balls"]]


def rack_shots(frames: list, rack: dict) -> list:
    """Shots of one rack: {"t0", "t1", "p0", "p1", "pots": [pot, ...], "foul", "after": layout}. The break is the
    first shot. Pots and layouts come from analyze(); the layout is taken just before the next shot."""
    start = rack["break"] if rack["break"] is not None else rack["start"]
    cue = cue_positions(frames, start - MOVE_LOOK, rack["end"])
    shots = []
    for s in find_shots(cue):
        if s["t1"] < start:
            continue
        if s["hidden"] and shots and _scratched(shots[-1], cue, s["t1"] + 1):
            continue  # the cue ball put back by hand after it was potted
        shots.append(s)
    if rack["pots"] and rack["end"] <= frames[-1]["f"]:
        # a rack that ended (not cut off by the video) ends with its last pot: the game ball, or the one before a
        # waived last ball; balls hit after it, before re-racking, are no shots
        shots = [s for s in shots if s["t0"] <= max(p["frame"] for p in rack["pots"])]
    for k, s in enumerate(shots):
        nxt = shots[k + 1]["t0"] if k + 1 < len(shots) else rack["end"]
        lo = s["t0"] if k else -1  # the break's pots (on_break, at the break frame) are its own
        s["pots"] = [p for p in rack["pots"] if lo <= p["frame"] < nxt]
        s["foul"] = _scratched(s, cue, nxt)
        s["after"] = _layout(frames, nxt)
    return shots


def innings(shots: list) -> list:
    """Turns at the table: [{"by", "shots", "pots", "end"}], end "miss", "foul" or "rack end". "by" is the player
    of the inning's pots when players.attribute() named them, else the other one of a neighbour, else None."""
    out, cur = [], None
    for s in shots:
        if cur is None:
            cur = {"by": None, "shots": [], "pots": 0, "end": "rack end"}
        cur["shots"].append(s)
        cur["pots"] += sum(1 for p in s["pots"] if not p.get("on_break"))
        named = [p["by"] for p in s["pots"] if p.get("by")]
        if named and cur["by"] is None:
            cur["by"] = max(set(named), key=named.count)
        if s["foul"] or not s["pots"]:
            cur["end"] = "foul" if s["foul"] else "miss"
            out.append(cur)
            cur = None
    if cur is not None:
        out.append(cur)
    for _ in range(2):  # name the rest by alternation, from both sides
        for a, b in zip(out, out[1:]):
            if b["by"] is None and a["by"] is not None:
                b["by"] = _other(a["by"])
            if a["by"] is None and b["by"] is not None:
                a["by"] = _other(b["by"])
    return out


def _other(who: str) -> str:
    return {"A": "B", "B": "A"}.get(who, who)


def player_stats(innings_by_rack: list) -> dict:
    """Per player: innings, shots, pots, misses, fouls."""
    stats: dict = {}
    for inns in innings_by_rack:
        for inn in inns:
            st = stats.setdefault(inn["by"], {"innings": 0, "shots": 0, "pots": 0, "misses": 0, "fouls": 0})
            st["innings"] += 1
            st["shots"] += len(inn["shots"])
            st["pots"] += inn["pots"]
            st["misses"] += inn["end"] == "miss"
            st["fouls"] += inn["end"] == "foul"
    return stats
