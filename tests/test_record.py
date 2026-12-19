"""offline.record: telling a still table from a moving one."""
import numpy as np

from offline import record as R

CORNERS = [(100, 100), (500, 100), (560, 340), (40, 340)]


def frame_with(ball_x=None, player=False):
    f = np.full((400, 600, 3), 60, np.uint8)
    f[100:340, 40:560] = (40, 120, 40)  # cloth (and the box around it)
    if ball_x is not None:
        f[200:216, ball_x:ball_x + 16] = 230
    if player:
        f[100:150, 40:80] = 200  # someone at the table's top-left: inside its box, outside the cloth
    return f


def test_ball_rolling_on_the_cloth_is_motion():
    area = R.table_area(CORNERS)
    before, after = (R._table_thumb(frame_with(x), area) for x in (250, 290))
    assert R.moved(after, before, area[1])


def test_still_table_and_people_beside_it_are_not_motion():
    area = R.table_area(CORNERS)
    still = R._table_thumb(frame_with(250), area)
    assert not R.moved(R._table_thumb(frame_with(250), area), still, area[1])
    assert not R.moved(R._table_thumb(frame_with(250, player=True), area), still, area[1])

