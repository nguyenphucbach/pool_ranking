from offline import elo as E


def test_the_player_who_wins_more_racks_rates_higher_and_points_are_kept():
    rating, played, _ = E.run([("X", "Y", ["A", "A", "A", "B"])], k=16, min_racks=0)
    assert rating["X"] > E.START > rating["Y"]
    assert abs(rating["X"] + rating["Y"] - 2 * E.START) < 1e-9 and played == {"X": 4, "Y": 4}


def test_a_match_is_foretold_from_the_ratings_before_it_only_once_both_played_enough():
    games = [("X", "Y", ["A"] * 5), ("X", "Z", ["A"] * 5), ("Y", "X", ["B", "B", "A"]), ("Z", "Y", ["A", "A", "B"])]
    _, _, checks = E.run(games, k=16, min_racks=5)
    # X rated over Y: X wins. Z lost its 5 to a stronger X, so it lost fewer points than Y: Z over Y, and Z wins
    assert checks == [(True, ("Y", "X")), (True, ("Z", "Y"))]
