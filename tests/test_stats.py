from offline import stats as S


def shot(inning, by, pots=0, foul=0):
    return {"inning": inning, "by": by, "pots": pots, "foul": foul}


def test_a_break_and_run_is_one_inning_from_the_break_to_the_rack_end():
    ev = S.rack_events([shot(1, "A", 2), shot(1, "A", 1), shot(1, "A", 1)], broke=True, break_pots=2, winner="A")
    assert len(ev) == 1 and ev[0]["break"] and ev[0]["break_pot"] and ev[0]["ran_out"]
    assert ev[0]["pots"] == 2  # the break's two left out


def test_a_dry_break_then_a_run_out_by_the_other_player():
    shots = [shot(1, "A"), shot(2, "B", 1), shot(2, "B", 1), shot(2, "B", 1)]
    brk, run = S.rack_events(shots, broke=True, break_pots=0, winner="B")
    assert brk["break"] and not brk["break_pot"] and not brk["ran_out"]
    assert not run["break"] and run["ran_out"] and run["pots"] == 3


def test_the_last_inning_is_no_run_out_when_it_fouled_or_the_other_player_won():
    assert not S.rack_events([shot(1, "A"), shot(2, "B", 1, foul=1)], True, 0, None)[-1]["ran_out"]
    assert not S.rack_events([shot(1, "A"), shot(2, "B", 1)], True, 0, "A")[-1]["ran_out"]
    assert S.rack_events([shot(1, "A"), shot(2, "B", 1)], True, 0, None)[-1]["ran_out"]  # winner not known


def test_break_pots_beyond_the_first_shots_are_not_taken_from_later_shots():
    ev = S.rack_events([shot(1, "A", 0), shot(2, "B", 1)], broke=True, break_pots=2, winner=None)
    assert ev[0]["pots"] == 0 and not ev[0]["break_pot"]


def test_a_rack_whose_break_is_not_in_the_video_has_no_break():
    ev = S.rack_events([shot(1, "A", 1), shot(1, "A")], broke=False, break_pots=0, winner=None)
    assert not ev[0]["break"] and ev[0]["pots"] == 1


def test_player_numbers_are_shares_of_breaks_and_innings():
    ev = [dict(e, rack=1) for e in S.rack_events([shot(1, "A", 1), shot(1, "A")], True, 1, None)]
    ev += [dict(e, rack=2) for e in S.rack_events([shot(1, "A", 0, foul=1)], True, 0, None)]
    n = S.player_numbers(ev)
    assert n["racks"] == 2 and n["breaks"] == 2 and n["innings"] == 0
    assert n["break_pot"] == 0.5 and n["break_foul"] == 0.5 and n["break_run"] == 0.0 and n["run_out"] is None
    assert n["balls_inn"] == 0.0 and n["foul_inn"] == 0.5


def test_spellings_that_differ_in_case_or_accents_are_one_player():
    import sqlite3
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE matches (player_a TEXT, player_b TEXT)")
    db.executemany("INSERT INTO matches VALUES (?, ?)", [("Dương Quốc Hoàng", "AJ MANAS"), ("DƯƠNG QUỐC HOÀNG", "Ko Pin Yi"),
                                                         ("Dương Quốc Hoàng", None), ("Duong Quoc Hoang", "Hùng")])
    who = S.player_names(db)
    assert {who["DƯƠNG QUỐC HOÀNG"], who["Duong Quoc Hoang"]} == {"Dương Quốc Hoàng"}
    assert who["Hùng"] == "Hùng" and who["AJ MANAS"] == "AJ MANAS"
