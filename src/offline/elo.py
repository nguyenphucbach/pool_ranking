"""Elo ratings from who won each rack, and how well they foretell matches they have not seen yet.

    python src/offline/elo.py [--db data/stats.db] [--k 16] [--min-racks 20]

Each rack with a known winner is one game. Matches are taken in the order they were saved (the videos' dates are not
kept), and matches with a handicap are left out (too few to learn what a ball given is worth). Before each match is
counted, the ratings so far foretell its winner (more racks won); the share foretold right, over matches whose two
players had both played at least --min-racks racks before, is the check. Ratings are then set against the ranks
titles gave (Spearman: a better rank, A, should have a higher rating).
"""
import argparse
import os
import sqlite3
import sys

from scipy.stats import spearmanr

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from offline.rank_stats import RANKS, player_ranks  # noqa: E402
from offline.stats import player_names  # noqa: E402

START = 1500.0


def matches(db: sqlite3.Connection) -> list:
    """[(player a, player b, [winner of each rack: "A"/"B"])] in saved order: named, no handicap, racks won known."""
    who = player_names(db)
    out = []
    for mid, a, b in db.execute("SELECT id, player_a, player_b FROM matches WHERE handicap IS NULL ORDER BY id"):
        wins = [w for (w,) in db.execute("SELECT winner FROM racks WHERE match_id = ? AND winner IN ('A', 'B') "
                                         "ORDER BY rack", (mid,))]
        if a and b and who[a] != who[b] and wins:
            out.append((who[a], who[b], wins))
    return out


def expected(ra: float, rb: float) -> float:
    return 1 / (1 + 10 ** ((rb - ra) / 400))


def run(games: list, k: float, min_racks: int) -> tuple:
    """(ratings, racks played, [(foretold right, match)]): Elo over the racks; each match foretold before it counts."""
    rating: dict = {}
    played: dict = {}
    checks = []
    for a, b, wins in games:
        ra, rb = rating.get(a, START), rating.get(b, START)
        won_a = wins.count("A")
        if played.get(a, 0) >= min_racks and played.get(b, 0) >= min_racks and won_a * 2 != len(wins) and ra != rb:
            checks.append(((ra > rb) == (won_a * 2 > len(wins)), (a, b)))
        for w in wins:  # one update per rack
            e = expected(ra, rb)
            s = 1.0 if w == "A" else 0.0
            ra, rb = ra + k * (s - e), rb - k * (s - e)
        rating[a], rating[b] = ra, rb
        played[a] = played.get(a, 0) + len(wins)
        played[b] = played.get(b, 0) + len(wins)
    return rating, played, checks


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default="data/stats.db")
    ap.add_argument("--k", type=float, default=16.0)
    ap.add_argument("--min-racks", type=int, default=20)
    args = ap.parse_args()
    db = sqlite3.connect(args.db)
    games = matches(db)
    rating, played, checks = run(games, args.k, args.min_racks)
    right = sum(c for c, _ in checks)
    print(f"{len(games)} matches, {sum(len(w) for _, _, w in games)} racks, {len(rating)} players")
    if checks:
        print(f"matches foretold before they counted (both players {args.min_racks}+ racks before): "
              f"{right}/{len(checks)} right ({right / len(checks):.0%}; a coin is 50%)")
    else:
        print(f"no match had both players at {args.min_racks}+ racks before it: nothing to check yet")
    ranks = player_ranks(db)
    pairs = [(RANKS.index(ranks[p]), r) for p, r in rating.items() if p in ranks and played[p] >= args.min_racks]
    if len(pairs) >= 5:
        rho, p = spearmanr([i for i, _ in pairs], [r for _, r in pairs])
        print(f"ranked players with {args.min_racks}+ racks: {len(pairs)}; rating vs rank Spearman rho {rho:.2f} "
              f"(p {p:.3f}; negative: better ranks rate higher)")
    else:
        print(f"ranked players with {args.min_racks}+ racks: {len(pairs)} (too few to set against ranks)")
    print("\nhighest rated (racks played):")
    top = sorted((p for p in rating if played[p] >= args.min_racks), key=rating.get, reverse=True)
    for p in top[:15]:
        print(f"  {rating[p]:6.0f}  {p} ({played[p]}){'  rank ' + ranks[p] if p in ranks else ''}")


if __name__ == "__main__":
    main()
