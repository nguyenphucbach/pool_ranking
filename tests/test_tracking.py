"""BallTracker and IDStabilizer."""
import numpy as np

from tracking.ball_tracker import BallTracker, _bhattacharyya, extract_color_feature
from tracking.id_stabilizer import IDStabilizer

FRAME = np.zeros((500, 1000, 3), np.uint8)


def det(x, y, label="ball", r=10):
    """YOLODetector tuple for a ball centred at image (x, y)."""
    return (x - r, y - r, x + r, y + r, x, y, label, 0.9)


def step(tracker, frame_id, centres, frame=FRAME):
    dets = [det(x, y) for x, y in centres]
    return tracker.update(frame, dets, frame_id, [(float(x), float(y)) for x, y in centres])


def ids_by_x(tracked):
    return [tid for tid, *_ in sorted(tracked, key=lambda o: o[1])]


def test_ids_stay_with_moving_balls():
    tr = BallTracker()
    first = ids_by_x(step(tr, 1, [(100, 100), (400, 100)]))
    for f in range(2, 12):
        out = step(tr, f, [(100 + 3 * f, 100), (400 - 3 * f, 100)])
        assert ids_by_x(out) == first
    assert len(set(first)) == 2


def test_removed_id_is_never_reused():
    tr = BallTracker()
    out = step(tr, 1, [(100, 100)])
    old_id = out[0][0]
    tr.remove_track(old_id)
    out = step(tr, 2, [(800, 400)])
    assert out[0][0] != old_id


def test_short_gap_keeps_the_id():
    tr = BallTracker()
    tid = step(tr, 1, [(100, 100)])[0][0]
    step(tr, 2, [])
    step(tr, 3, [])
    assert step(tr, 4, [(102, 100)])[0][0] == tid


def test_color_feature_is_normalized_and_distinguishes_colors():
    red = np.zeros((40, 40, 3), np.uint8)
    red[:] = (0, 0, 255)
    blue = np.zeros((40, 40, 3), np.uint8)
    blue[:] = (255, 0, 0)
    h_red = extract_color_feature(red, 0, 0, 40, 40)
    h_blue = extract_color_feature(blue, 0, 0, 40, 40)
    assert abs(float(h_red.sum()) - 1.0) < 1e-5
    assert _bhattacharyya(h_red, h_red) < 1e-3
    assert _bhattacharyya(h_red, h_blue) > 0.9


def test_empty_crop_gives_uniform_histogram():
    h = extract_color_feature(FRAME, 50, 50, 50, 50)
    assert np.allclose(h, 1.0 / len(h))


def test_stabilizer_smooths_a_brief_id_swap():
    st = IDStabilizer()
    raw = [5, 5, 5, 8, 5, 5]
    out = [st.update([(tid, 100.0, 100.0, "ball")])[0][0] for tid in raw]
    assert out == [5] * len(raw)


def test_stabilizer_keeps_separate_slots_apart():
    st = IDStabilizer()
    out = st.update([(1, 100.0, 100.0, "ball"), (2, 600.0, 100.0, "ball")])
    assert [o[0] for o in out] == [1, 2]
    out = st.update([(1, 102.0, 100.0, "ball"), (2, 602.0, 100.0, "ball")])
    assert [o[0] for o in out] == [1, 2]
    assert out[0][1] == 102.0  # positions pass through unchanged
