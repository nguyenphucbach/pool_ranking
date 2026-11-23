"""Who potted each ball: the player at the table is the one not in their seat.

In a match the player not shooting sits in their own seat. The two seats are found from the recording's people
(record.py) as the two spots taken by turns: at most pots exactly one of them is taken (spectators sit at the same
time, not by turns). With one seat taken and the other empty, the empty seat's owner is shooting; a pot with both
or neither taken goes with the nearest pot of the same rack that is clear. Whose seat is whose comes from the rack
winners (scoreboard.py): at the last pot of a rack the winner is shooting. Without seats in view, the shirt of the
person nearest the cue ball is used, in two groups named the same way.

    players: A and B, as in the scoreboard boxes (A's box first)
"""
import numpy as np

CELL = 80  # image px: a seat is a cell of this grid where a person's box center sits
LOOK_S = 1.0  # seconds before a pot (its last sighting) to look at the seats and the shooter
SEAT_MIN, SEAT_MAX = 0.15, 0.85  # a seat is taken at this share of the pots, at least and at most
SEATS_CLEAR = 0.6  # the two seats must be taken by turns (one taken, one empty) at this share of the pots
SEATS_APART = 3  # cells: the two seats are at least this far apart (one person moving a little is not two seats)


def attribute(frames: list, racks: list, fps: float, corners: list) -> None:
    """Set pot["by"] = "A", "B" or None for each pot in play of each rack (racks from analyze(), each with its
    "winner" from the scoreboard, or None). corners: the table's 4 corners in the image (the recording's)."""
    people = [x for x in frames if "people" in x]
    pots = [p for r in racks for p in r["pots"] if not p["on_break"]]
    for p in pots:
        p["by"] = None
    if not people or not pots:
        return
    at = np.array([x["f"] for x in people])
    look = [_around(people, at, p["frame"] - LOOK_S * fps) for p in pots]
    ends = _rack_ends(racks)
    seats = _seats(look, min(y for _, y in corners))
    if seats is not None:
        # under the naming "first seat is A's": A shoots when only the second seat is taken
        guess = [None if _taken(s1, cells) == _taken(s2, cells) else ("A" if _taken(s2, cells) else "B")
                 for cells, _ in look for s1, s2 in [seats]]
        guess = _fill(guess, racks)
        first = _vote(guess, ends, pots)
        if first is not None:
            for p, g in zip(pots, guess):
                p["by"] = None if g is None else (g if first == "A" else _other(g))
            return
    shirts = [_shooter_shirt(frames, p["frame"] - LOOK_S * fps, persons) for p, (_, persons) in zip(pots, look)]
    groups = _two_groups(shirts)
    if groups is None:
        return
    first = _vote([("A" if g == 0 else "B") if g is not None else None for g in groups], ends, pots)
    if first is not None:
        for p, g in zip(pots, groups):
            p["by"] = None if g is None else (first if g == 0 else _other(first))


def _around(people: list, at: np.ndarray, f: float) -> tuple:
    """(cells with a person, persons) over the people lines in the LOOK_S before frame f."""
    i = int(np.searchsorted(at, f))
    cells, persons = set(), []
    for x in people[max(0, i - 3):i + 1]:
        for p in x["people"]:
            cells.add((int((p[0] + p[2]) / 2 // CELL), int((p[1] + p[3]) / 2 // CELL)))
            persons.append(p)
    return cells, persons


def _seats(look: list, far_edge: float):
    """The two cells, each taken at SEAT_MIN to SEAT_MAX of the pots, with exactly one of them taken at the most
    pots (at least SEATS_CLEAR); None if no pair is taken by turns. Seats are behind the far end of the table (above
    its far edge in the image, far_edge): lower down, players stand to shoot and hide whoever sits behind them,
    which looks like taking turns too."""
    n = len(look)
    cand = []
    for c in set().union(*[cells for cells, _ in look]):
        if (c[1] + 0.5) * CELL > far_edge + CELL:
            continue
        taken = [_taken(c, cells) for cells, _ in look]
        if SEAT_MIN <= sum(taken) / n <= SEAT_MAX:
            cand.append((c, taken))
    best = None
    for i in range(len(cand)):
        for j in range(i + 1, len(cand)):
            (a, b), (c, d) = cand[i][0], cand[j][0]
            if max(abs(a - c), abs(b - d)) < SEATS_APART:
                continue
            clear = sum(x != y for x, y in zip(cand[i][1], cand[j][1]))
            if best is None or clear > best[0]:
                best = (clear, cand[i][0], cand[j][0])
    return None if best is None or best[0] < SEATS_CLEAR * n else (best[1], best[2])


def _taken(seat: tuple, cells: set) -> bool:
    """Someone in the seat's cell or a cell next to it (a person on a cell edge moves across it)."""
    return any((seat[0] + dx, seat[1] + dy) in cells for dx in (-1, 0, 1) for dy in (-1, 0, 1))


def _fill(guess: list, racks: list) -> list:
    """Each None takes the nearest guess (by pot order) within the same rack."""
    out, k = list(guess), 0
    for r in racks:
        n = sum(1 for p in r["pots"] if not p["on_break"])
        idx = range(k, k + n)
        known = [i for i in idx if guess[i] is not None]
        for i in idx:
            if out[i] is None and known:
                out[i] = guess[min(known, key=lambda j: abs(j - i))]
        k += n
    return out


def _rack_ends(racks: list) -> list:
    """[(index of the rack's last pot in play among all pots in play, winner)] for racks with a winner."""
    out, k = [], -1
    for r in racks:
        k += sum(1 for p in r["pots"] if not p["on_break"])
        if r.get("winner") and any(not p["on_break"] for p in r["pots"]):
            out.append((k, r["winner"]))
    return out


def _vote(guess: list, ends: list, pots: list):
    """guess: per pot, the player under one naming ("A"/"B") or None. Returns what that naming's "A" really is:
    "A" if the guesses agree with the winners at the rack ends at least as often as not, else "B"; None with no
    winner to go by."""
    same = sum(1 for k, w in ends if guess[k] == w)
    differ = sum(1 for k, w in ends if guess[k] is not None and guess[k] != w)
    if same == differ == 0:
        return None
    return "A" if same >= differ else "B"


def _other(who: str) -> str:
    return "B" if who == "A" else "A"


def _shooter_shirt(frames: list, f: float, persons: list):
    """The shirt (L/2, a, b) of the person nearest the cue ball last seen before frame f."""
    cue = None
    for x in frames:
        if x["f"] > f:
            break
        for b in x["balls"]:
            if b[6] == "cueball":
                cue = ((b[2] + b[4]) / 2, (b[3] + b[5]) / 2)
    if cue is None:
        return None
    best = None
    for p in persons:
        if p[5] is None:
            continue
        d = np.hypot(max(p[0] - cue[0], 0, cue[0] - p[2]), max(p[1] - cue[1], 0, cue[1] - p[3]))
        if best is None or d < best[0]:
            best = (d, (0.5 * p[5], p[6], p[7]))
    return None if best is None else best[1]


def _two_groups(shirts: list):
    """2-means on the shirts: per pot 0, 1 or None (no shirt)."""
    X = np.array([s for s in shirts if s is not None], float)
    if len(X) < 2:
        return None
    c = X[[int(np.argmin(X[:, 0])), int(np.argmax(X[:, 0]))]].copy()
    for _ in range(20):
        lab = np.argmin(((X[:, None] - c[None]) ** 2).sum(-1), 1)
        c = np.array([X[lab == j].mean(0) if (lab == j).any() else c[j] for j in range(2)])
    it = iter(lab.tolist())
    return [None if s is None else next(it) for s in shirts]
