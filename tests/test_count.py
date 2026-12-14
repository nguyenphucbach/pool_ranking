"""BallCount (10-ball): on table (cue included) + potted = 11."""
from game.count import BallCount


def settle(c, observed, detected_pots=0, frames=None, settled=True):
    for f in range(frames or c.settle_frames):
        c.update(observed, detected_pots, settled=settled, frame_id=f)


def shot(c, frames=5):
    settle(c, observed=0, frames=frames, settled=False)


def test_total_is_always_eleven():
    c = BallCount()
    for detected in range(0, 14):
        assert c.on_table(detected) + c.potted(detected) == 11


def test_total_follows_the_game():
    c = BallCount(total=10)  # 9-ball
    assert c.on_table(0) == 10 and c.on_table(3) + c.potted(3) == 10


def test_missed_pot_is_found_by_recounting(capsys):
    c = BallCount()
    shot(c)
    settle(c, observed=10, frames=c.settle_frames - 1)
    assert c.potted(0) == 0  # not held long enough yet
    settle(c, observed=10, frames=1)
    assert (c.on_table(0), c.potted(0)) == (10, 1)
    assert "[RECOUNT] potted 0 -> 1" in capsys.readouterr().out


def test_false_pot_is_undone_by_recounting():
    c = BallCount()
    assert c.potted(2) == 2  # two pots detected...
    settle(c, observed=10, detected_pots=2)  # ...but 10 balls are on the table
    assert c.potted(2) == 1


def test_detected_pots_add_on_top_of_a_recount():
    c = BallCount()
    shot(c)
    settle(c, observed=5)  # video starts mid-rack: 4 object balls + cue, seen after the first shot
    assert c.potted(0) == 6
    assert (c.on_table(1), c.potted(1)) == (4, 7)  # one more pot detected later


def test_no_recount_during_a_shot_or_with_a_flickering_count():
    c = BallCount()
    settle(c, observed=7, settled=False, frames=100)
    assert c.potted(0) == 0
    for f in range(100):
        c.update(7 if f % 5 else 8, 0, settled=True, frame_id=f)
    assert c.potted(0) == 0


def test_counts_stay_in_range_and_new_rack_resets():
    c = BallCount()
    shot(c)
    settle(c, observed=0)
    assert c.potted(0) == 10 and c.on_table(0) == 1  # the cue ball is never potted
    settle(c, observed=14)
    assert c.potted(0) == 0
    shot(c)
    settle(c, observed=3)
    c.new_rack()
    assert c.potted(0) == 0 and c.on_table(0) == 11


def test_fewer_balls_count_as_a_missed_pot_only_right_after_a_shot():
    """Two touching balls seen as one between shots must not look like a pot."""
    c = BallCount()
    settle(c, observed=10)  # video start, no shot yet
    assert c.potted(0) == 0
    shot(c)
    settle(c, observed=11)  # first settled stretch after the shot agrees
    settle(c, observed=10)  # later, a merge: no shot in between
    assert c.potted(0) == 0
    shot(c)
    settle(c, observed=10)
    assert c.potted(0) == 1


def test_mismatch_is_flagged_only_after_it_holds(capsys):
    c = BallCount()
    for f in range(c.mismatch_hold_frames - 1):
        c.update(9, 0, settled=False, frame_id=f)  # expected 11
    assert not c.mismatch and c.seen == 9
    c.update(9, 0, settled=False, frame_id=99)
    assert c.mismatch
    assert "[MISMATCH] seen 9 balls, expected 11" in capsys.readouterr().out
    c.update(11, 0, settled=False, frame_id=100)
    assert not c.mismatch
    assert "[MATCH] seen 11 balls again" in capsys.readouterr().out


def test_brief_flicker_is_not_a_mismatch():
    c = BallCount()
    for f in range(100):
        c.update(10 if f % 5 == 0 else 11, 0, settled=False, frame_id=f)
    assert not c.mismatch


def test_a_count_by_identity_may_find_a_missed_pot_any_time_the_table_is_still():
    c = BallCount()
    for f in range(c.settle_frames):
        c.update(10, 0, settled=True, frame_id=f, by_identity=True)  # no shot just before
    assert c.potted(0) == 1
