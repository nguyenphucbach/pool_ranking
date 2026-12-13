"""offline.rank_stats: the ranks' numbers side by side, and the tests over them."""
import sqlite3

from offline import rank_stats


def test_players_get_the_rank_their_match_title_gave_them():
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE matches (id, player_a, player_b, rank_a, rank_b)")
    db.executemany("INSERT INTO matches VALUES (?, ?, ?, ?, ?)",
                   [(1, "Tài", "Huy", "G", "H"), (2, None, "Nam", None, "F"), (3, "X", "Y", "QG", None)])
    assert rank_stats.player_ranks(db) == {"Tài": "G", "Huy": "H", "Nam": "F"}


def test_only_ranked_players_seen_in_enough_racks_are_grouped_best_rank_first():
    ev = {"break": False, "break_pot": False, "break_foul": False, "pots": 1, "foul": False, "ran_out": False}
    players = {"a": [dict(ev, rack=(1, r)) for r in range(3)], "b": [dict(ev, rack=(2, 1))],
               "c": [dict(ev, rack=(3, r)) for r in range(4)], "d": [dict(ev, rack=(4, r)) for r in range(5)]}
    groups = rank_stats.by_rank(players, {"a": "H", "b": "H", "c": "F"}, min_racks=3)
    assert list(groups) == ["F", "H"]
    assert [name for name, _ in groups["H"]] == ["a"]


def test_a_number_falling_with_the_rank_has_a_negative_rho():
    groups = {r: [(f"{r}{i}", {"balls_inn": base + i / 100}) for i in range(6)]
              for r, base in [("F", 1.5), ("G", 1.0), ("H", 0.5)]}
    c = rank_stats.compare(groups, "balls_inn")
    assert c["rho"] < -0.8 and c["spearman_p"] < 0.01 and c["kruskal_p"] < 0.01


def test_no_test_when_every_value_is_the_same():
    groups = {r: [(f"{r}{i}", {"foul_inn": 0.0}) for i in range(5)] for r in "GH"}
    assert rank_stats.compare(groups, "foul_inn")["kruskal_p"] is None
