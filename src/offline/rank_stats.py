"""Do the ranks (A best ... K) play differently? Each player's numbers (stats.py), grouped by the rank the video's title
gave them, with tests of whether the differences are more than chance.

    python src/offline/rank_stats.py [--db data/stats.db] [--min-racks 3] [--min-players 5]

The unit is the player, not the rack: one player's racks are not independent of each other, so a player seen in many
racks counts once (their own rate). Only ranks with at least --min-players players are compared.
    Kruskal-Wallis   do the ranks' distributions differ at all (no order assumed, no normal curve assumed)
    Spearman rho     does the number rise or fall with the rank (A=1 ... K=10); negative: better ranks are higher
"""
import argparse
import os
import sqlite3
import sys

from scipy import stats as sp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from offline.stats import load, player_names, player_numbers  # noqa: E402

RANKS = "ABCDEFGHIK"  # Vietnamese amateur ranks, best first (there is no J)
METRICS = ["break_pot", "break_foul", "break_run", "run_out", "balls_inn", "foul_inn"]


def player_ranks(db: sqlite3.Connection) -> dict:
    """{player name: rank} from the matches whose title gave it (the names stats.load uses)."""
    out = {}
    who = player_names(db)
    for mid, a, b, ra, rb in db.execute("SELECT id, player_a, player_b, rank_a, rank_b FROM matches"):
        for name, rank in ((who.get(a) or f"A of match {mid}", ra), (who.get(b) or f"B of match {mid}", rb)):
            if rank and len(rank) == 1 and rank in RANKS:
                out[name] = rank
    return out


def by_rank(players: dict, ranks: dict, min_racks: int) -> dict:
    """{rank: [(player, numbers)]}: the ranked players seen in at least min_racks racks."""
    out: dict = {}
    for name, events in players.items():
        n = player_numbers(events)
        if name in ranks and n["racks"] >= min_racks:
            out.setdefault(ranks[name], []).append((name, n))
    return dict(sorted(out.items(), key=lambda kv: RANKS.index(kv[0])))


def compare(groups: dict, metric: str) -> dict:
    """The metric's per-rank values and the two tests over them (None where too few values)."""
    vals = {r: [n[metric] for _, n in ps if n[metric] is not None] for r, ps in groups.items()}
    vals = {r: v for r, v in vals.items() if v}
    out = {"values": vals, "kruskal_p": None, "rho": None, "spearman_p": None}
    if len(vals) >= 2 and len({x for v in vals.values() for x in v}) > 1:
        out["kruskal_p"] = sp.kruskal(*vals.values()).pvalue
        xs = [RANKS.index(r) + 1 for r, v in vals.items() for _ in v]
        ys = [x for v in vals.values() for x in v]
        rho = sp.spearmanr(xs, ys)
        out["rho"], out["spearman_p"] = rho.statistic, rho.pvalue
    return out


def median(v: list) -> float:
    s = sorted(v)
    return (s[len(s) // 2] + s[(len(s) - 1) // 2]) / 2


def main() -> None:
    a = argparse.ArgumentParser(description="Compare the ranks' numbers and test the differences")
    a.add_argument("--db", default="data/stats.db")
    a.add_argument("--min-racks", type=int, default=3, help="leave out players seen in fewer racks")
    a.add_argument("--min-players", type=int, default=5, help="leave out ranks with fewer players")
    args = a.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if not os.path.exists(args.db):
        sys.exit(f"no database at {args.db}")
    db = sqlite3.connect(args.db)
    groups = by_rank(load(db), player_ranks(db), args.min_racks)
    left_out = {r: len(ps) for r, ps in groups.items() if len(ps) < args.min_players}
    groups = {r: ps for r, ps in groups.items() if len(ps) >= args.min_players}
    if len(groups) < 2:
        sys.exit(f"fewer than 2 ranks with {args.min_players}+ players (have: {left_out})")
    print("players per rank: " + ", ".join(f"{r} {len(ps)}" for r, ps in groups.items())
          + (f"   (left out, too few: {left_out})" if left_out else ""))
    print(f"racks per player, median: " + ", ".join(
        f"{r} {median([n['racks'] for _, n in ps]):.0f}" for r, ps in groups.items()))
    print(f"\n{'metric':<11}" + "".join(f"{'median ' + r:>10}" for r in groups) + f"{'Kruskal p':>11}{'rho':>7}{'p':>8}")
    for m in METRICS:
        c = compare(groups, m)
        meds = "".join(f"{median(c['values'][r]) if r in c['values'] else float('nan'):>10.3f}" for r in groups)
        tests = (f"{c['kruskal_p']:>11.3f}{c['rho']:>7.2f}{c['spearman_p']:>8.3f}" if c["kruskal_p"] is not None
                 else f"{'-':>11}{'-':>7}{'-':>8}")
        print(f"{m:<11}{meds}{tests}")
    print(f"\n{len(METRICS)} metrics tested: a p under {0.05 / len(METRICS):.3f} (0.05 / {len(METRICS)}, Bonferroni) is "
          "a difference unlikely to be chance alone")


if __name__ == "__main__":
    main()
