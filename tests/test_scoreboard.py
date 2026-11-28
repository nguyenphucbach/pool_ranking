"""offline.scoreboard: rack winners from score boxes changing."""
import numpy as np

from offline import scoreboard as S

RACKS = [{"start": 0, "end": 1000}, {"start": 1100, "end": 3000}, {"start": 3100, "end": 5000}]


def test_each_score_change_goes_to_the_earliest_rack_without_a_winner_even_if_the_board_is_late():
    # rack 1's point shows only after rack 2 started; rack 3 is cut off
    assert S.rack_winners(RACKS, [(1500, 1), (2900, 0)]) == [1, 0, None]
    # a change after the next rack has ended belongs to a later rack, not to one still without a winner
    assert S.rack_winners(RACKS, [(5500, 0)]) == [None, None, 0]
    # both boxes at once is the board being hidden or shown, not a point
    assert S.rack_winners(RACKS, [(900, 0), (900, 1), (1500, 1)]) == [1, None, None]


def digit(k):
    t = np.zeros((24, 24), np.float32)
    t[4:20, 6 + 4 * k:10 + 4 * k] = 255  # a different stroke per score
    return t


def test_a_score_box_change_is_found_and_a_hidden_board_is_not_one():
    frames = list(range(0, 200 * 30, 30))
    a = [digit(0)] * 100 + [digit(1)] * 100           # player A scores at sample 100
    b = [digit(2)] * 200
    blank = np.full((24, 24), 128, np.float32)
    for i in range(150, 165):                          # a replay hides the board: both boxes change at once
        a[i] = b[i] = blank
    found = S.changes(frames, [np.array(a), np.array(b)])
    assert len(found) == 1 and found[0][1] == 0 and abs(found[0][0] - frames[100]) <= S.SIDE * 30


def test_a_score_change_no_rack_found_can_take_is_a_missed_rack():
    # two racks found with a long gap: the board changes three times, one of them in the gap
    racks = [{"start": 0, "end": 1000}, {"start": 5000, "end": 6000}]
    winners, missed = S.assign(racks, [(1050, 0), (3000, 1), (6050, 0)])
    assert winners == [0, 0] and missed == [3000]
    assert S.assign(RACKS, [(1500, 1), (2900, 0)])[1] == []  # all taken: nothing missed
