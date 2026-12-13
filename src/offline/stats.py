"""Each player's skill numbers over all saved matches: break, run-outs, balls per inning (beyond won and lost).

    python src/offline/stats.py [--db data/stats.db] [--min-racks 3]

Per player (by name; spellings that differ only in case or accents are one player):
    racks       racks played (with a known shooter)
    breaks      breaks seen (the rack's break in the video and its shooter known)
    break_pot   share of breaks that potted a ball and did not foul
    break_foul  share of breaks that fouled (cue ball potted)
    break_run   share of breaks after which the breaker ran the rack in that same inning
    innings     turns at the table after the break; run_out is the share that ran the rack out (the rack's last
                inning, ended by a pot, not a foul, and the rack won by that player when its winner is known)
    balls_inn   balls potted per inning, break pots left out
    foul_inn    share of innings ended by a foul
A safety still counts as a miss (shots.py), so these do not tell safeties apart yet.
"""
import argparse
import os
import re
import sqlite3
import sys
import unicodedata
from collections import Counter
from itertools import groupby


def name_key(name: str) -> str:
    """The name without case, accents or punctuation: "DƯƠNG QUỐC HOÀNG" and "Duong Quoc Hoang" are one key."""
    n = unicodedata.normalize("NFD", name.replace("Đ", "D").replace("đ", "d"))
    return re.sub(r"[^a-z0-9]+", " ", "".join(c for c in n if not unicodedata.combining(c)).lower()).strip()


def player_names(db: sqlite3.Connection) -> dict:
    """{name as saved: the player's name}: each spelling of one key goes to its most used spelling."""
    seen = Counter(n for row in db.execute("SELECT player_a, player_b FROM matches") for n in row if n)
    best: dict = {}
    for n, c in seen.most_common():  # ties: the first saved wins
        best.setdefault(name_key(n), n)
    return {n: best[name_key(n)] for n in seen}


def rack_events(shots: list, broke: bool, break_pots: int, winner: str | None) -> list:
    """One rack's events per inning: [{"by", "break", "break_pot", "break_foul", "pots", "foul", "ran_out"}].
    shots: the rack's rows in order {"inning", "by", "pots", "foul"}; broke: the break is in the video (the first
    shot is it); break_pots: balls the break dropped."""
    out = []
    innings = [list(g) for _, g in groupby(shots, key=lambda s: s["inning"])]
    for k, inn in enumerate(innings):
        last = inn[-1]
        is_break = broke and k == 0
        # the break's pots are its first shot's; more on the board than that shot has: the break was not seen as a shot
        dropped = min(break_pots, inn[0]["pots"]) if is_break else 0
        pots = sum(s["pots"] for s in inn) - dropped
        ran_out = (k == len(innings) - 1 and last["pots"] > 0 and not last["foul"]
                   and (winner is None or winner == last["by"]))
        out.append({"by": inn[0]["by"], "break": is_break, "break_pot": is_break and dropped > 0 and not inn[0]["foul"],
                    "break_foul": is_break and bool(inn[0]["foul"]), "pots": pots, "foul": bool(last["foul"]),
                    "ran_out": ran_out})
    return out


def player_numbers(events: list) -> dict:
    """Counts and rates of one player's inning events (rack_events rows, each with "rack": a rack key)."""
    breaks = [e for e in events if e["break"]]
    after = [e for e in events if not e["break"]]
    n = {"racks": len({e["rack"] for e in events}), "breaks": len(breaks), "innings": len(after)}

    def rate(part, whole):
        return round(part / whole, 3) if whole else None
    n["break_pot"] = rate(sum(e["break_pot"] for e in breaks), len(breaks))
    n["break_foul"] = rate(sum(e["break_foul"] for e in breaks), len(breaks))
    n["break_run"] = rate(sum(e["ran_out"] for e in breaks), len(breaks))
    n["run_out"] = rate(sum(e["ran_out"] for e in after), len(after))
    n["balls_inn"] = rate(sum(e["pots"] for e in events), len(events))
    n["foul_inn"] = rate(sum(e["foul"] for e in events), len(events))
    return n


def load(db: sqlite3.Connection) -> dict:
    """{player name: [inning events]} over all saved matches; innings whose shooter is not known are left out."""
    who = player_names(db)
    names = {mid: (who.get(a), who.get(b)) for mid, a, b in db.execute("SELECT id, player_a, player_b FROM matches")}
    racks = {(m, r): (bf is not None, w) for m, r, bf, w in db.execute(
        "SELECT match_id, rack, break_frame, winner FROM racks")}
    break_pots = dict(((m, r), n) for m, r, n in db.execute(
        "SELECT match_id, rack, COUNT(*) FROM pots WHERE on_break = 1 GROUP BY match_id, rack"))
    rows = db.execute("SELECT match_id, rack, inning, by, pots, foul FROM shots ORDER BY match_id, rack, shot")
    out: dict = {}
    for key, g in groupby(rows, key=lambda r: (r[0], r[1])):
        shots = [{"inning": i, "by": by, "pots": p, "foul": f} for _, _, i, by, p, f in g]
        broke, winner = racks.get(key, (False, None))
        for e in rack_events(shots, broke, break_pots.get(key, 0), winner):
            a, b = names.get(key[0], (None, None))
            name = {"A": a or f"A of match {key[0]}", "B": b or f"B of match {key[0]}"}.get(e["by"])
            if name:
                out.setdefault(name, []).append(dict(e, rack=key))
    return out


def main() -> None:
    a = argparse.ArgumentParser(description="Each player's break, run-out and per-inning numbers")
    a.add_argument("--db", default="data/stats.db")
    a.add_argument("--min-racks", type=int, default=3, help="leave out players seen in fewer racks")
    args = a.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if not os.path.exists(args.db):
        sys.exit(f"no database at {args.db}")
    rows = [(name, player_numbers(ev)) for name, ev in load(sqlite3.connect(args.db)).items()]
    rows = sorted((r for r in rows if r[1]["racks"] >= args.min_racks), key=lambda r: -r[1]["racks"])
    cols = ["racks", "breaks", "break_pot", "break_foul", "break_run", "innings", "run_out", "balls_inn", "foul_inn"]
    print(f"{'player':28s}" + "".join(f"{c:>11s}" for c in cols))
    for name, n in rows:
        print(f"{name[:28]:28s}" + "".join(f"{'-' if n[c] is None else n[c]:>11}" for c in cols))


if __name__ == "__main__":
    main()
