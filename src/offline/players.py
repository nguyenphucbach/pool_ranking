"""Who potted each ball.

By default every pot in play of a rack is its winner's (scoreboard.py): in top play a rack is mostly one player's
run, and the winner shoots its last pots. The seats can do better where players trade turns: the player not
shooting sits in their own seat, so the two seats are the two spots taken by turns (at most pots exactly one is
taken; spectators sit at the same time); with one taken and the other empty, the empty seat's owner is shooting,
and a pot with both or neither taken goes with the nearest clear pot of its rack. Seats are trusted only when they
agree with the winner at the last pot of every won rack, for at least SEATS_PROOF racks: a camera that shows other
seats, or none, is caught that way. Racks without a known winner then get nothing (None) unless seats are trusted.

Where a turn passes only on a miss or a foul (9-ball), the innings (shots.py) do better still: the winner shoots the
inning of the rack's last pot, and innings alternate before it. Not in 10-ball, where a ball in a pocket not called
passes the turn with no sign of it on the table.

    players: A and B, as in the scoreboard boxes (A's box first)
"""
import numpy as np

from offline import shots

CELL = 80  # image px: a seat is a cell of this grid where a person's box center sits
LOOK_S = 1.0  # seconds before a pot (its last sighting) to look at the seats and the shooter
SEAT_MIN, SEAT_MAX = 0.15, 0.85  # a seat is taken at this share of the pots, at least and at most
SEATS_CLEAR = 0.6  # the two seats must be taken by turns (one taken, one empty) at this share of the pots
SEATS_APART = 3  # cells: the two seats are at least this far apart (one person moving a little is not two seats)
SEATS_PROOF = 2  # won racks whose last pot the seats must call right before they are trusted


def attribute(frames: list, racks: list, fps: float, corners: list, turns: bool = False) -> None:
    """Set pot["by"] = "A", "B" or None for each pot in play of each rack (racks from analyze(), each with its
    "winner" from the scoreboard, or None). corners: the table's 4 corners in the image (the recording's).
    turns: a turn passes only on a miss or a foul, both seen as cue ball moves (9-ball; not 10-ball, where a ball in
    a pocket not called passes it too): then a won rack's pots go by its innings (by_turns())."""
    people = [x for x in frames if "people" in x]
    pots = [p for r in racks for p in r["pots"] if not p["on_break"]]
    for p in pots:
        p["by"] = None
    if not people or not pots:
        return
    at = np.array([x["f"] for x in people])
    look = [_around(people, at, p["frame"] - LOOK_S * fps) for p in pots]
    ends = _rack_ends(racks)
    seats, by_seats = _seats(look, min(y for _, y in corners)), False
    if seats is not None:
        # under the naming "first seat is A's": A shoots when only the second seat is taken
        guess = [None if _taken(s1, cells) == _taken(s2, cells) else ("A" if _taken(s2, cells) else "B")
                 for cells, _ in look for s1, s2 in [seats]]
        guess = _fill(guess, racks)
        first = _vote(guess, ends, pots)
        if first is not None:
            named = [None if g is None else (g if first == "A" else _other(g)) for g in guess]
            if len(ends) >= SEATS_PROOF and all(named[k] == w for k, w in ends):
                for p, g in zip(pots, named):
                    p["by"] = g
                by_seats = True
    if not by_seats:
        for r in racks:  # each rack is its winner's run
            for p in r["pots"]:
                if not p["on_break"]:
                    p["by"] = r.get("winner")
    if turns:
        for r in racks:
            by_turns(frames, r)


def by_turns(frames: list, rack: dict) -> None:
    """The winner shoots the inning of the rack's last pot in play, and innings alternate before it: each pot in play
    goes to its inning's player. Nothing changes in a rack without a winner."""
    w = rack.get("winner")
    if not w:
        return
    inns = shots.innings(shots.rack_shots(frames, rack))
    scoring = [k for k, inn in enumerate(inns) if any(not p["on_break"] for s in inn["shots"] for p in s["pots"])]
    if not scoring:
        return
    for k, inn in enumerate(inns):
        who = w if (scoring[-1] - k) % 2 == 0 else _other(w)
        for s in inn["shots"]:
            for p in s["pots"]:
                if not p["on_break"]:
                    p["by"] = who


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
