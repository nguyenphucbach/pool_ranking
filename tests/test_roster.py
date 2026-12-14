"""offline.roster: one row per player over all saved matches."""
from offline import roster, store


def test_the_key_leaves_out_accents_case_brackets_and_reads_o_as_0_beside_digits():
    assert roster.name_key("HUY C3oo (G)") == "huy c300"
    assert roster.name_key("DƯƠNG QUÓC HOANG (TPHCM)") == "duong quoc hoang"
    assert roster.name_key("Dương Quốc Hoàng") == "duong quoc hoang"
    assert roster.name_key("SINH MÓM") == "sinh mom"  # "o" in a word without digits stays a letter


def test_spellings_of_one_player_are_one_and_other_players_are_not():
    names = ["HUY C300", "HUY C3oo", "HUY C300", "NGUYỄN HOÀNG", "NGUYỄN HOÀNG ANH", "VĂN SINH", "VAN SINH."]
    who = roster.players_of(names)
    assert who["HUY C3oo"] == who["HUY C300"] == "huy c300"
    assert who["VAN SINH."] == who["VĂN SINH"]
    assert who["NGUYỄN HOÀNG"] != who["NGUYỄN HOÀNG ANH"]


def shot(t0, pots, foul=False):
    return {"t0": t0, "pots": [{}] * pots, "foul": foul, "after": []}


def rack(start, winner, innings):
    return {"start": start, "break": start, "end": start + 900, "winner": winner,
            "pots": [{"frame": start + 1, "color": None, "on_break": True}], "innings": innings}


def test_a_players_numbers_add_up_over_matches_whatever_the_spelling():
    db = store.connect(":memory:")
    base = {"source": "s", "video": "v", "fps": 30.0}
    # match 1: Huy (A) breaks, potting 1 on the break and 2 more, misses; Sinh runs out (3 pots)
    m1 = [rack(0, "B", [{"by": "A", "shots": [shot(0, 1), shot(10, 1), shot(20, 1), shot(30, 0)]},
                        {"by": "B", "shots": [shot(40, 1), shot(50, 1), shot(60, 1)]}])]
    store.save_match(db, dict(base, clip_start=0.0, players=("HUY C300", "SINH MÓM"), ranks=("G", None)), m1)
    # match 2: the board read "HUY C3oo" (B this time); he fouls, then wins the rack
    m2 = [rack(0, "B", [{"by": "A", "shots": [shot(0, 0)]}, {"by": "B", "shots": [shot(10, 0, foul=True)]},
                        {"by": "A", "shots": [shot(20, 0)]}, {"by": "B", "shots": [shot(30, 2)]}])]
    store.save_match(db, dict(base, clip_start=60.0, players=("KHOA", "HUY C3oo"), ranks=(None, "G")), m2)
    rows = {r["player"]: r for r in roster.table(db)}
    huy = rows["huy c300"]
    assert huy["name"] in ("HUY C300", "HUY C3oo") and huy["rank"] == "G"
    assert (huy["matches"], huy["racks"], huy["racks_won"]) == (2, 2, 1)
    assert (huy["innings"], huy["shots"], huy["pots"]) == (3, 6, 4)  # the break's own pot is not a pot in play
    assert (huy["misses"], huy["fouls"]) == (1, 1)
    sinh = rows["sinh mom"]
    assert (sinh["racks_won"], sinh["innings"], sinh["pots"], sinh["misses"]) == (1, 1, 3, 0)  # ran out


def test_a_break_seen_from_another_camera_takes_its_pots_out_of_the_shot_they_fall_in():
    db = store.connect(":memory:")
    # the first shot seen pots nothing; the 2 balls of the break (another camera) fall in the second shot's time
    r = dict(rack(0, "A", [{"by": "A", "shots": [shot(0, 0)]}, {"by": "B", "shots": [shot(10, 3), shot(20, 0)]}]),
             pots=[{"frame": 12, "color": None, "on_break": True}, {"frame": 13, "color": None, "on_break": True},
                   {"frame": 14, "color": None, "on_break": False}])
    store.save_match(db, {"source": "s", "video": "v", "fps": 30.0, "clip_start": 0.0, "players": ("A1", "B1"),
                          "ranks": (None, None)}, [r])
    rows = {x["player"]: x for x in roster.table(db)}
    assert rows["a1"]["pots"] == 0 and rows["b1"]["pots"] == 1  # not -2 and 3
