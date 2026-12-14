"""Each player's numbers over all saved matches: one row per player, however the board spelled the name.

    python src/offline/roster.py                       # print the table (data/stats.db)
    python src/offline/roster.py --csv outputs/players.csv

Names are read off scoreboards, so the same player comes as "HUY C300" and "HUY C3oo", with or without accents, a
rank "(G)" or a city "(TPHCM)" after it. Names are matched on a key (no accents, case or brackets; "o" read for
"0" in a word with digits), then names whose keys are nearly the same (SAME) are taken as one player. Two players
with one name (common in Vietnam) are counted as one: nothing on the board tells them apart yet.

Per player: matches, racks played and won (racks whose winner is known), innings, shots, pots in play, innings
ending in a miss or a foul, and the rank most often seen (from titles or boards).
"""
import argparse
import csv
import difflib
import os
import re
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from offline import store  # noqa: E402
from offline.discover import plain  # noqa: E402

SAME = 0.9  # keys this alike (0-1) are one player: "nguyen van a" / "nguyen van a." yes, "nguyen hoang anh" no


def name_key(name: str) -> str:
    """'HUY C3oo (G)' -> 'huy c300'."""
    text = re.sub(r"\([^)]*\)", " ", plain(name or ""))
    words = []
    for w in re.findall(r"[a-z0-9]+", text):
        if any(c.isdigit() for c in w):
            w = w.replace("o", "0").replace("l", "1").replace("i", "1")
        words.append(w)
    return " ".join(words)


def players_of(names: list) -> dict:
    """{name: player key}: names with the same key, or keys at least SAME alike, go to one player (the key of
    the name seen most)."""
    seen = Counter(name_key(n) for n in names if name_key(n))
    keys = [k for k, _ in seen.most_common()]
    owner = {}
    for k in keys:  # most seen first: a rarer spelling joins a commoner one
        owner[k] = next((o for o in dict.fromkeys(owner.values())
                         if difflib.SequenceMatcher(None, k, o).ratio() >= SAME), k)
    return {n: owner[name_key(n)] for n in names if name_key(n)}


def table(db) -> list:
    """One row per player, most racks first."""
    matches = db.execute("SELECT id, player_a, player_b, rank_a, rank_b FROM matches").fetchall()
    who = players_of([n for _, a, b, _, _ in matches for n in (a, b) if n])
    rows: dict = {}

    def row(key):
        return rows.setdefault(key, {"player": key, "names": Counter(), "ranks": Counter(), "matches": 0,
                                     "racks": 0, "racks_won": 0, "innings": 0, "shots": 0, "pots": 0,
                                     "misses": 0, "fouls": 0})

    side = {}  # (match id, 'A'/'B') -> player key
    for mid, a, b, ra, rb in matches:
        for s, name, rank in (("A", a, ra), ("B", b, rb)):
            if name in who:
                r = row(who[name])
                side[(mid, s)] = who[name]
                r["names"][name] += 1
                r["matches"] += 1
                if rank:
                    r["ranks"][rank] += 1
    for mid, winner in db.execute("SELECT match_id, winner FROM racks WHERE winner IS NOT NULL"):
        for s in "AB":
            if (mid, s) in side:
                r = rows[side[(mid, s)]]
                r["racks"] += 1
                r["racks_won"] += winner == s
    on_break: dict = {}  # (match, rack) -> frames of the balls potted on the break, not pots in play
    for mid, rack, f in db.execute("SELECT match_id, rack, frame FROM pots WHERE on_break = 1"):
        on_break.setdefault((mid, rack), []).append(f)
    shots = db.execute("SELECT match_id, rack, shot, inning, by, pots, foul, frame FROM shots "
                       "ORDER BY match_id, rack, shot").fetchall()
    innings: dict = {}
    for k, (mid, rack, shot, inning, by, pots, foul, f0) in enumerate(shots):
        # a shot's pots are those from its start to the next shot's (the first shot's from the rack's start), as
        # shots.rack_shots counts them; a break shown from another camera may fall in a later shot's
        nxt = shots[k + 1] if k + 1 < len(shots) else None
        f1 = nxt[7] if nxt and nxt[:2] == (mid, rack) else float("inf")
        lo = f0 if shot > 1 else float("-inf")
        inn = innings.setdefault((mid, rack, inning), {"by": by, "shots": 0, "pots": 0, "end": None})
        inn["shots"] += 1
        inn["pots"] += pots - sum(lo <= f < f1 for f in on_break.get((mid, rack), []))
        inn["end"] = "foul" if foul else "miss" if not pots else None  # the inning's last shot decides
    for (mid, rack, inning), inn in innings.items():
        if (mid, inn["by"]) not in side:
            continue  # an inning whose player is not known
        r = rows[side[(mid, inn["by"])]]
        r["innings"] += 1
        r["shots"] += inn["shots"]
        r["pots"] += inn["pots"]
        r["misses"] += inn["end"] == "miss"
        r["fouls"] += inn["end"] == "foul"
    out = []
    for r in rows.values():
        r["name"] = r.pop("names").most_common(1)[0][0]
        ranks = r.pop("ranks")
        r["rank"] = ranks.most_common(1)[0][0] if ranks else None
        out.append(r)
    return sorted(out, key=lambda r: (-r["racks"], -r["matches"], r["player"]))


def main() -> None:
    a = argparse.ArgumentParser(description="Each player's numbers over all saved matches")
    a.add_argument("--db", default="data/stats.db")
    a.add_argument("--csv", help="also write the table to this CSV file")
    args = a.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    db = store.connect(args.db)
    rows = table(db)
    gaps = db.execute("SELECT COUNT(*), COALESCE(SUM(racks_missed), 0) FROM matches WHERE racks_missed > 0").fetchone()
    db.close()
    cols = ["name", "rank", "matches", "racks", "racks_won", "innings", "shots", "pots", "misses", "fouls"]
    print(f"{'player':28} {'rank':>4} {'match':>5} {'racks':>5} {'won':>4} {'inn':>4} {'shots':>5} {'pots':>4} "
          f"{'miss':>4} {'foul':>4} {'pots/inn':>8}")
    for r in rows:
        per = f"{r['pots'] / r['innings']:.2f}" if r["innings"] else "-"
        print(f"{r['name'][:28]:28} {r['rank'] or '-':>4} {r['matches']:>5} {r['racks']:>5} {r['racks_won']:>4} "
              f"{r['innings']:>4} {r['shots']:>5} {r['pots']:>4} {r['misses']:>4} {r['fouls']:>4} {per:>8}")
    print(f"{len(rows)} players")
    if gaps[0]:
        print(f"{gaps[0]} matches have racks missed by the analysis ({gaps[1]} in all, from the board): "
              f"their players' numbers leave those racks out")
    if args.csv:
        os.makedirs(os.path.dirname(args.csv) or ".", exist_ok=True)
        with open(args.csv, "w", newline="", encoding="utf-8-sig") as f:  # BOM: Excel reads the accents
            w = csv.DictWriter(f, cols + ["player"])
            w.writeheader()
            w.writerows({c: r[c] for c in cols + ["player"]} for r in rows)
        print(f"written to {args.csv}")


if __name__ == "__main__":
    main()
