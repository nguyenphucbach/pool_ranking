"""offline.players: who potted each ball, from the two players' seats."""
from offline import players as P

CORNERS = [(600, 400), (1000, 400), (1200, 900), (400, 900)]  # the table's far edge is at y = 400


def frame(f, persons):
    return {"f": f, "balls": [], "people": [[x - 30, y - 60, x + 30, y + 60, 0.9, 50, 128, 128] for x, y in persons]}


def test_the_player_out_of_their_seat_potted_and_seats_are_named_by_the_rack_winners():
    # seat L at (200, 250) and seat R at (1300, 250), behind the table; a spectator sits at (700, 120) all along
    by_truth = list("AAABBB") + list("BBAA")
    frames, pots = [], []
    for i, who in enumerate(by_truth):
        f = 1000 + 600 * i
        sitting = [(1300, 250)] if who == "A" else [(200, 250)]  # A's seat is L: B sits in R while A shoots
        frames += [frame(f - 60 + d, sitting + [(700, 120)]) for d in (0, 10, 20, 30, 40, 50, 60)]
        pots.append({"frame": f, "on_break": False})
    racks = [{"pots": pots[:6], "winner": "B"}, {"pots": pots[6:], "winner": "A"}]
    P.attribute(frames, racks, fps=30.0, corners=CORNERS)
    assert [p["by"] for p in pots] == by_truth


def test_one_person_on_a_cell_edge_is_not_two_seats():
    look = [({(2, 3)} if i % 2 else {(3, 3)}, []) for i in range(10)]  # one person moving across a cell edge
    assert P._seats(look, far_edge=400) is None


def test_without_seats_that_check_out_each_rack_is_its_winners_run():
    # nobody sits in view: no seats, so each rack goes to its winner; a rack cut off by the video end gets none
    frames = [frame(f, [(700, 120)]) for f in range(0, 9000, 10)]
    pots = [{"frame": 1000 + 600 * i, "on_break": False} for i in range(9)]
    racks = [{"pots": pots[:4], "winner": "B"}, {"pots": pots[4:7], "winner": "A"}, {"pots": pots[7:], "winner": None}]
    P.attribute(frames, racks, fps=30.0, corners=CORNERS)
    assert [p["by"] for p in pots] == list("BBBBAAA") + [None, None]
