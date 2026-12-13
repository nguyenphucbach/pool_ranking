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
