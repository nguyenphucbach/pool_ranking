"""NineBallCount: on table (cue included) + potted = 10."""
from game.count import NineBallCount


def settle(c, observed, detected_pots=0, frames=None, settled=True):
    for f in range(frames or c.settle_frames):
        c.update(observed, detected_pots, settled=settled, frame_id=f)


def test_total_is_always_ten():
    c = NineBallCount()
    for detected in range(0, 12):
        assert c.on_table(detected) + c.potted(detected) == 10


def shot(c, frames=5):
    settle(c, observed=0, frames=frames, settled=False)


def test_missed_pot_is_found_by_recounting(capsys):
    c = NineBallCount()
    shot(c)
    settle(c, observed=9, frames=c.settle_frames - 1)
    assert c.potted(0) == 0  # not held long enough yet
    settle(c, observed=9, frames=1)
    assert (c.on_table(0), c.potted(0)) == (9, 1)
    assert "[RECOUNT] potted 0 -> 1" in capsys.readouterr().out


def test_false_pot_is_undone_by_recounting():
    c = NineBallCount()
    assert c.potted(2) == 2  # two pots detected...
    settle(c, observed=9, detected_pots=2)  # ...but 9 balls are on the table
    assert c.potted(2) == 1


def test_detected_pots_add_on_top_of_a_recount():
    c = NineBallCount()
    shot(c)
    settle(c, observed=5)  # video starts mid-rack: 4 object balls + cue, seen after the first shot
    assert c.potted(0) == 5
    assert (c.on_table(1), c.potted(1)) == (4, 6)  # one more pot detected later


def test_no_recount_during_a_shot_or_with_a_flickering_count():
    c = NineBallCount()
    settle(c, observed=7, settled=False, frames=100)
    assert c.potted(0) == 0
    for f in range(100):
        c.update(7 if f % 5 else 8, 0, settled=True, frame_id=f)
    assert c.potted(0) == 0


def test_counts_stay_in_range_and_new_rack_resets():
    c = NineBallCount()
    shot(c)
    settle(c, observed=0)
    assert c.potted(0) == 9 and c.on_table(0) == 1  # the cue ball is never potted
    settle(c, observed=14)
    assert c.potted(0) == 0
    shot(c)
    settle(c, observed=3)
    c.new_rack()
    assert c.potted(0) == 0 and c.on_table(0) == 10


def test_fewer_balls_count_as_a_missed_pot_only_right_after_a_shot():
    """Two touching balls seen as one between shots must not look like a pot."""
    c = NineBallCount()
    settle(c, observed=9)  # video start, no shot yet
    assert c.potted(0) == 0
    shot(c)
    settle(c, observed=10)  # first settled stretch after the shot agrees
    settle(c, observed=9)  # later, a merge: no shot in between
    assert c.potted(0) == 0
    shot(c)
    settle(c, observed=9)
    assert c.potted(0) == 1
