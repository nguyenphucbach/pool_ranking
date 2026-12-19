"""Labels, TableScale, TableMapper, overlay smoke tests."""
import cv2
import numpy as np
import pytest

from game import overlay
from game.cloth import ClothCheck
from game.labels import is_cue_stick, is_cueball
from game.scale import TableScale
from preprocessing.table_mapper import TableMapper


@pytest.mark.parametrize("label", ["cueball", "Cue Ball", "cue-ball", "white", "WhiteBall"])
def test_cueball_labels(label):
    assert is_cueball(label)
    assert not is_cue_stick(label)


def test_cue_stick_is_not_cueball():
    assert is_cue_stick("cue")
    assert not is_cueball("cue")
    assert not is_cueball("ball")


def test_scale_keeps_defaults_without_balls(mapper):
    s = TableScale()
    s.update([], mapper)
    assert s.ball_radius_table_px == 12.0
    assert s.contact_distance == 25.0


def test_scale_follows_ball_size(mapper):
    s = TableScale()
    # 20x20 box -> image radius 10; identity mapping -> table radius 10
    s.update([(0, 0, 20, 20, 10, 10, "ball", 0.9)], mapper)
    assert s.ball_radius_table_px == pytest.approx(10.0)
    assert s.contact_distance == pytest.approx(22.0)
    assert s.pocket_radius == pytest.approx(45.0)
    assert s.pocket_outer_radius_px == pytest.approx(45.0)
    assert s.prediction_error_threshold == 20.0  # max(15, 2r)


def test_mapper_identity_quad():
    m = TableMapper()
    m.set_manual_corners(np.float32([[0, 0], [1000, 0], [1000, 500], [0, 500]]))
    assert m.map_point(500, 250) == (500, 250)


def test_mapper_round_trip_on_perspective_quad():
    m = TableMapper()
    m.set_manual_corners(np.float32([[486, 284], [896, 284], [1080, 600], [250, 600]]))
    tx, ty = m.map_point(660, 450)
    assert 0 <= tx <= TableMapper.DST_W and 0 <= ty <= TableMapper.DST_H
    ix, iy = m.inverse_map_point(tx, ty)
    assert abs(ix - 660) <= 2 and abs(iy - 450) <= 2


def test_order_points_any_click_order():
    clicks = np.float32([[1080, 600], [486, 284], [250, 600], [896, 284]])
    ordered = TableMapper.order_points(clicks)
    assert ordered.tolist() == [[486, 284], [896, 284], [1080, 600], [250, 600]]


def test_order_points_low_side_view():
    """A side view at a low angle: the near-left corner has a smaller x + y than the far-left one."""
    clicks = np.float32([[125, 538], [975, 372], [300, 372], [1150, 538]])
    ordered = TableMapper.order_points(clicks)
    assert ordered.tolist() == [[300, 372], [975, 372], [1150, 538], [125, 538]]


def test_end_view_puts_long_rails_on_the_table_long_side():
    """Camera behind a short rail: the left and right image rails are the long rails, so side pockets sit on them."""
    tl, tr, br, bl = (486, 284), (896, 284), (1080, 600), (250, 600)
    m = TableMapper()
    m.set_manual_corners(np.float32([tl, tr, br, bl]), end_view=True)
    for img_pt, table_pt in ((bl, (0, 0)), (tl, (1000, 0)), (tr, (1000, 500))):
        tx, ty = m.map_point(*img_pt)
        assert abs(tx - table_pt[0]) <= 1 and abs(ty - table_pt[1]) <= 1
    side_x, side_y = m.inverse_map_point(500, 0)  # side pocket: on the left rail, between bl and tl
    assert min(bl[0], tl[0]) <= side_x <= max(bl[0], tl[0]) and tl[1] < side_y < bl[1]
    m.set_manual_corners(np.float32([tl, tr, br, bl]))  # side view: (500, 0) is on the top image edge
    assert abs(m.inverse_map_point(500, 0)[1] - 284) <= 1


def test_overlay_draws_without_changing_inputs(mapper):
    out = np.zeros((500, 1000, 3), np.uint8)
    objects = [(1, 100.0, 100.0, "ball"), (2, 300.0, 300.0, "cueball")]
    before = list(objects)
    overlay.draw_overlay(out, mapper, objects, {1}, ball_radius=12.0, shot_active=True, shot_state="ACTIVE",
                         target_path=[(100.0, 100.0), (150.0, 150.0)], show_strike=True,
                         table_polygon=np.int32([[0, 0], [999, 0], [999, 499], [0, 499]]),
                         balls_on_table=1, potted=0, seen=1, mismatch=False)
    assert out.any()
    assert objects == before
    assert tuple(out[88, 100]) == overlay.GREEN  # moving ball: box edge at radius 12 (identity mapper)
    assert tuple(out[288, 300]) == overlay.GRAY  # still during a shot


def test_draw_path_with_one_point_draws_nothing(mapper):
    out = np.zeros((50, 50, 3), np.uint8)
    overlay.draw_path(out, mapper, [(10.0, 10.0)], overlay.YELLOW, 2)
    assert not out.any()


def test_cloth_check_tells_bare_cloth_from_a_covered_spot(mapper):
    frame = np.full((500, 1000, 3), (150, 120, 60), np.uint8)  # blue-grey cloth (BGR)
    cv2.circle(frame, (300, 250), 12, (255, 255, 255), -1)  # a ball
    cv2.rectangle(frame, (600, 100), (800, 400), (20, 20, 20), -1)  # a player's dark shirt
    c = ClothCheck()
    assert not c.is_bare(frame, mapper, 500.0, 250.0, 12.0)  # not learned yet: never claims bare
    c.learn(frame, np.int32([[0, 0], [999, 0], [999, 499], [0, 499]]))
    assert c.is_bare(frame, mapper, 500.0, 250.0, 12.0)
    assert not c.is_bare(frame, mapper, 300.0, 250.0, 12.0)
    assert not c.is_bare(frame, mapper, 700.0, 250.0, 12.0)
