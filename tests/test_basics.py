"""Labels, TableScale, TableMapper, overlay smoke tests."""
import numpy as np
import pytest

from game import overlay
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


def test_overlay_draws_without_changing_inputs(mapper):
    out = np.zeros((500, 1000, 3), np.uint8)
    objects = [(1, 100.0, 100.0, "ball"), (2, 300.0, 300.0, "cueball")]
    balls = [(90, 90, 110, 110, 100, 100, "ball", 0.9), (290, 290, 310, 310, 300, 300, "cueball", 0.9)]
    before = list(objects)
    overlay.draw_overlay(out, mapper, balls, objects, {1, 2}, shot_active=True, shot_state="ACTIVE",
                         target_path=[(100.0, 100.0), (150.0, 150.0)], show_strike=True,
                         table_polygon=np.int32([[0, 0], [999, 0], [999, 499], [0, 499]]),
                         balls_on_table=1, potted=0)
    assert out.any()
    assert objects == before


def test_draw_path_with_one_point_draws_nothing(mapper):
    out = np.zeros((50, 50, 3), np.uint8)
    overlay.draw_path(out, mapper, [(10.0, 10.0)], overlay.YELLOW, 2)
    assert not out.any()
