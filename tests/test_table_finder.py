"""preprocessing.table_finder: the table's corners found from the picture."""
import cv2
import numpy as np
import pytest

from preprocessing import table_finder as T

CLOTH = (150, 110, 40)  # BGR: blue cloth
SURFACE = [(560, 250), (1060, 250), (1250, 800), (370, 800)]  # tl, tr, br, bl


def table(rail_like_cloth: bool) -> np.ndarray:
    im = np.full((1080, 1920, 3), (40, 60, 90), np.uint8)  # brown room
    outer = np.array([(500, 200), (1120, 200), (1340, 880), (280, 880)], np.int32)
    cv2.fillPoly(im, [outer], CLOTH if rail_like_cloth else (30, 30, 30))
    if rail_like_cloth:  # the rails: cloth colour, broken all over by sights, seams and highlights
        for y in range(200, 880, 30):
            for x in range(280 + (y % 60), 1340, 60):
                cv2.rectangle(im, (x, y), (x + 22, y + 22), (230, 230, 230), -1)
    cv2.fillPoly(im, [np.array(SURFACE, np.int32)], CLOTH)
    cv2.polylines(im, [np.array(SURFACE, np.int32)], True, (90, 60, 20), 4)  # the cushion nose: a darker line
    cv2.circle(im, (900, 500), 12, (255, 255, 255), -1)  # a ball
    return im


@pytest.fixture
def no_cushion(monkeypatch):
    monkeypatch.setattr(T, "FAR_EDGE", 0)


def close(got, want, px):
    return all(np.hypot(g[0] - w[0], g[1] - w[1]) <= px for g, w in zip(got, want))


def test_the_corners_of_the_cloth_are_found_in_order(no_cushion):
    got = T.find_corners([table(rail_like_cloth=False)] * 3)
    assert close(got, SURFACE, 8), got


def test_a_rail_the_colour_of_the_cloth_is_not_taken_for_cloth(no_cushion):
    got = T.find_corners([table(rail_like_cloth=True)] * 3)
    assert close(got, SURFACE, 15), got  # was 60-120 px out before moving sides to solid cloth


def test_a_player_in_some_frames_does_not_move_the_corners(no_cushion):
    frames = [table(False) for _ in range(5)]
    for f in frames[:2]:
        cv2.rectangle(f, (300, 600), (500, 1080), (20, 20, 20), -1)  # someone over the near left corner
    assert close(T.find_corners(frames), SURFACE, 8)


def test_the_far_side_reaches_past_the_cloth_to_the_far_pockets():
    got = np.array(T.find_corners([table(rail_like_cloth=False)] * 3), float)
    s = np.array(SURFACE, float)
    assert close(got[2:], s[2:], 8)  # the near corners stay on the cloth
    assert 10 < s[0, 1] - got[0, 1] < 80 and 10 < s[1, 1] - got[1, 1] < 80  # the far ones are above it


def test_corners_covering_the_whole_frame_or_a_sliver_are_no_table():
    shape = (1080, 1920, 3)
    assert T.plausible(SURFACE, shape)
    assert not T.plausible([(0, 0), (1919, 0), (1919, 1079), (0, 1079)], shape)  # the whole frame
    assert not T.plausible([(300, 760), (1800, 760), (1800, 775), (300, 772)], shape)  # a flat sliver
    # rails taken for cloth: a corner far below the picture, the outline crossing itself
    assert not T.plausible([(-371, 1587), (492, 572), (1081, 574), (241, 504)], (720, 1280))
    # a corner taken from a bump on the outline: the far side slopes steeply
    assert not T.plausible([(182, 413), (824, 175), (1067, 568), (238, 563)], (720, 1280))


def test_guess_view_side_and_end():
    assert T.guess_view([(300, 372), (975, 372), (1150, 538), (125, 538)]) == "side"  # a side view at a low angle
    assert T.guess_view([(367, 18), (878, 16), (1090, 523), (76, 525)]) == "end"  # from behind a short rail


def test_outlines_that_are_no_table():
    assert T.table_shaped([(599, 174), (798, 169), (941, 695), (264, 695)])  # a high camera at the table's end
    assert T.table_shaped([(300, 372), (975, 372), (1150, 538), (125, 538)])  # a side view at a low angle
    assert not T.table_shaped([(100, 0), (1180, 0), (1000, 600), (280, 600)])  # widens away: took in the wall
    assert not T.table_shaped([(148, 198), (169, 198), (292, 329), (21, 377)])  # a far rail of a few px
    assert not T.table_shaped([(100, 400), (1100, 400), (1150, 440), (60, 440)])  # a line across the cloth


def test_checked_corners_trusts_the_model_when_they_differ(monkeypatch, tmp_path):
    frames = [np.zeros((720, 1280, 3), np.uint8)]
    colour = [(300, 200), (980, 200), (1150, 600), (130, 600)]
    weights = tmp_path / "w.pt"
    weights.write_bytes(b"")
    monkeypatch.setattr(T, "CORNER_MODEL", str(weights))
    monkeypatch.setattr(T, "find_corners", lambda f: colour)
    near = [(x + 10, y) for x, y in colour]
    monkeypatch.setattr(T, "model_corners", lambda f: near)
    assert T.checked_corners(frames) == colour  # they agree: the colour's outline
    far = [(x + 200, y) for x, y in colour]
    monkeypatch.setattr(T, "model_corners", lambda f: far)
    assert T.checked_corners(frames) == far  # they differ: the model's
    monkeypatch.setattr(T, "model_corners", lambda f: None)
    assert not T.plausible(T.checked_corners(frames), frames[0].shape)  # no table seen
