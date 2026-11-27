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


def test_with_turns_a_won_racks_pots_go_by_its_innings():
    # cue ball shots at 100 (pots), 1000 (a miss: the turn passes), 2000 and 3000 (pots); B wins: the last inning is
    # B's, the one before A's
    spots = [(100, 100), (300, 150), (500, 300), (700, 200), (300, 300)]
    shot_at = [100, 1000, 2000, 3000]
    frames = []
    for f in range(0, 5002, 2):
        k = sum(1 for s in shot_at if f >= s + 20)
        moving = next((s for s in shot_at if s <= f < s + 20), None)
        if moving is not None:
            a, b = spots[shot_at.index(moving)], spots[shot_at.index(moving) + 1]
            t = (f - moving) / 20
            pos = (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)
        else:
            pos = spots[k]
        fr = {"f": f, "balls": [[pos[0], pos[1], 0, 0, 10, 10, "cueball", 0.9, 250, 128, 128]]}
        if f % 8 == 0:
            fr["people"] = [[670, 60, 730, 180, 0.9, 50, 128, 128]]
        frames.append(fr)
    pots = [{"frame": f, "on_break": False} for f in (150, 2050, 3050)]
    rack = {"start": 0, "break": None, "end": 4000, "pots": pots, "winner": "B"}
    P.attribute(frames, [rack], fps=30.0, corners=CORNERS)
    assert [p["by"] for p in pots] == ["B", "B", "B"]  # without turns: the winner's run
    P.attribute(frames, [rack], fps=30.0, corners=CORNERS, turns=True)
    assert [p["by"] for p in pots] == ["A", "B", "B"]
