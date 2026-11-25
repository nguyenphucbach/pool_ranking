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
SCRATCH_GONE = 60  # video frames the cue ball stays unseen after a shot: it was potted
POCKETS = [(x, y) for x in (0, 500, 1000) for y in (0, 500)]  # table space 1000 x 500
POCKET_PX = 80  # the cue ball last seen this close to a pocket before it went unseen


def cue_positions(frames: list, start: int, stop: int) -> list:
    """[(frame, (x, y) or None)] over [start, stop): the cue ball when exactly one detection is labelled so."""
    out = []
    for fr in frames:
        if start <= fr["f"] < stop:
            cues = [b for b in fr["balls"] if b[6] == "cueball"]
            out.append((fr["f"], (cues[0][0], cues[0][1]) if len(cues) == 1 else None))
    return out


def find_shots(cue: list) -> list:
    """Cue ball moves: [{"t0", "t1", "p0", "p1", "hidden"}], p0 where it sat before, p1 where it was last seen
    moving. A ball seen again elsewhere after a long absence is "hidden": shot while the player stood in front of
    it, or put back by hand after a foul (rack_shots() tells them apart)."""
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
            continue
        if run is not None and f - run["t1"] > SHOT_GAP:
            shots.append(run)
            run = None
        if moved:
            if run is None:
                run = {"t0": back[0], "t1": f, "p0": back[1], "p1": p, "hidden": hidden}
            else:
                run["t1"], run["p1"] = f, p
    if run is not None:
        shots.append(run)
    return shots


def _scratched(shot: dict, cue: list, until: int) -> bool:
    """The cue ball went unseen for SCRATCH_GONE after the shot, last seen near a pocket."""
    after = [f for f, p in cue if shot["t1"] < f < until and p is not None]
    gone = (after[0] if after else until) - shot["t1"]
    return gone >= SCRATCH_GONE and _near_pocket(shot["p1"])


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
