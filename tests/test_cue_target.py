"""CueStick, CuePath, StrikeDetector, TargetTracker."""
import pytest

from game.cue import CuePath, CueStick, StrikeDetector, closest_point_on_box
from game.target import TargetTracker


def test_closest_point_on_box():
    assert closest_point_on_box(0, 0, 10, 10, (5, 5)) == (5, 5)    # inside
    assert closest_point_on_box(0, 0, 10, 10, (20, 5)) == (10, 5)  # right of box
    assert closest_point_on_box(10, 10, 0, 0, (-5, -5)) == (0, 0)  # corners given in any order


# ---------------------------------------------------------------- stick

def test_stick_touching_cue_ball_is_active_at_once(mapper):
    s = CueStick()
    s.update_active([(95.0, 50.0, 99.0, 150.0)], (100.0, 100.0), mapper)
    assert s.active is not None and s.active[0] == 0


def test_far_stick_needs_long_candidacy(mapper):
    s = CueStick()
    for _ in range(s.activation_frames - 1):
        s.update_active([(0.0, 0.0, 10.0, 10.0)], (100.0, 100.0), mapper)
    assert s.active is None
    s.update_active([(0.0, 0.0, 10.0, 10.0)], (100.0, 100.0), mapper)
    assert s.active is not None


def test_stick_moving_toward_cue_ball_is_detected():
    s = CueStick()
    for k in range(4):  # stick box closes in on the ball at (100, 100)
        stick = (60.0 + 3 * k, 95.0, 70.0 + 3 * k, 105.0, 0, 0, "cue", 0.9)
        cueball = (95, 95, 105, 105, 100, 100, "cueball", 0.9)
        s.update_proximity([stick, cueball])
    assert s.near_ball_frames == 4
    assert s.motion_detected


def test_proximity_resets_without_cue_ball():
    s = CueStick()
    s.near_ball_frames, s.motion_detected = 3, True
    s.update_proximity([(60, 95, 70, 105, 0, 0, "cue", 0.9)])
    assert s.near_ball_frames == 0 and not s.motion_detected


# ---------------------------------------------------------------- path

def test_cue_path_predicts_while_hidden_and_only_records_detections(mapper, scale):
    p = CuePath(mapper, inside_image=lambda x, y: True)
    for pos in [(100.0, 100.0), (110.0, 100.0)]:
        cue_pos, detected = p.prepare(pos, scale)
        p.update(cue_pos, detected, scale)
    assert len(p.trajectory) == 2

    cue_pos, detected = p.prepare(None, scale)  # ball hidden: velocity 10 px * decay 0.85
    assert not detected
    assert cue_pos == pytest.approx((118.5, 100.0))
    p.update(cue_pos, detected, scale)
    assert len(p.trajectory) == 2  # predictions are not recorded


def test_cue_path_stops_predicting_after_a_few_frames(mapper, scale):
    p = CuePath(mapper, inside_image=lambda x, y: True)
    for pos in [(100.0, 100.0), (101.0, 100.0)]:
        p.update(*p.prepare(pos, scale), scale)
    for _ in range(p.occlusion_max_predict_frames):
        assert p.prepare(None, scale)[0] is not None
    assert p.prepare(None, scale)[0] is None


def test_cue_path_rejects_points_outside_table(mapper, scale):
    p = CuePath(mapper, inside_image=lambda x, y: False)
    p.update(*p.prepare((100.0, 100.0), scale), scale)
    assert p.trajectory == []


# ---------------------------------------------------------------- strike

def feed_spike(strike, stick, scale, positions):
    prev = None
    results = []
    for f, pos in enumerate(positions, start=1):
        results.append(strike.update_spike(pos, True, prev, stick, scale, f))
        prev = pos
    return results


def test_strike_on_speed_jump_from_rest(scale, capsys):
    strike = StrikeDetector()
    still = [(100.0, 100.0)] * 5
    feed_spike(strike, CueStick(), scale, still + [(110.0, 100.0)])
    assert strike.detected and strike.frame == 6
    assert "[STRIKE] Cue strike at frame 6" in capsys.readouterr().out
    assert strike.visible(6) and not strike.visible(6 + strike.display_frames)


def test_teleport_is_not_a_strike(scale):
    strike = StrikeDetector()
    results = feed_spike(strike, CueStick(), scale, [(100.0, 100.0)] * 5 + [(400.0, 100.0)])
    assert results[-1] is True  # caller must drop target and stick state
    assert not strike.detected
    assert strike.speed_history == []


def test_contact_strike(mapper, scale, capsys):
    strike = StrikeDetector()
    touching = (0, 95.0, 50.0, 99.0, 150.0, 1.0)  # active stick box right next to the ball
    for f in range(1, strike.contact_threshold + 1):
        strike.update_contact((100.0, 100.0), touching, mapper, scale, f)
    assert strike.detected
    assert "[CONTACT STRIKE]" in capsys.readouterr().out


def test_soft_strike(mapper, scale, capsys):
    """Stick centre close to the ball for 2 frames, ball creeps forward 2 px per frame."""
    strike = StrikeDetector()
    stick = (0, 80.0, 90.0, 100.0, 110.0, 5.0)  # centre (90, 100)
    for f, x in zip((1, 2, 3), (100.0, 102.0, 104.0)):
        strike.update_soft((x, 100.0), stick, mapper, scale, f)
    assert strike.soft_detected and strike.detected and strike.frame == 3
    assert "[SOFT STRIKE] Cue strike at frame 3" in capsys.readouterr().out


def test_soft_strike_not_repeated_after_a_strike(mapper, scale):
    strike = StrikeDetector()
    strike.detected = True
    stick = (0, 80.0, 90.0, 100.0, 110.0, 5.0)
    for f, x in zip((1, 2, 3), (100.0, 102.0, 104.0)):
        strike.update_soft((x, 100.0), stick, mapper, scale, f)
    assert not strike.soft_detected


def test_strike_reset():
    strike = StrikeDetector()
    strike.detected, strike.frame, strike.speed_history = True, 5, [1.0]
    strike.reset()
    assert not strike.detected and strike.frame is None and strike.speed_history == []


# ---------------------------------------------------------------- target

def test_target_locks_on_nearest_object_ball_after_strike(scale, capsys):
    t = TargetTracker()
    objs = [(0, 100.0, 100.0, "cueball"), (4, 115.0, 100.0, "ball"), (5, 300.0, 100.0, "ball")]
    t.update(objs, shot_active=True, strike_detected=True, contact_distance=scale.contact_distance)
    assert t.ball_id == 4 and t.locked
    assert t.path == [(115.0, 100.0), (115.0, 100.0)]  # start point + this frame
    assert "[TARGET] Ball 4 selected" in capsys.readouterr().out

    objs[1] = (4, 130.0, 100.0, "ball")
    t.update(objs, shot_active=True, strike_detected=True, contact_distance=scale.contact_distance)
    assert t.path[-1] == (130.0, 100.0)


def test_no_target_when_nothing_is_close(scale):
    t = TargetTracker()
    objs = [(0, 100.0, 100.0, "cueball"), (5, 300.0, 100.0, "ball")]
    t.update(objs, shot_active=True, strike_detected=True, contact_distance=scale.contact_distance)
    assert t.ball_id is None and t.path is None


def test_no_target_outside_a_shot_or_before_strike(scale):
    objs = [(0, 100.0, 100.0, "cueball"), (4, 115.0, 100.0, "ball")]
    t = TargetTracker()
    t.update(objs, shot_active=False, strike_detected=True, contact_distance=scale.contact_distance)
    t.update(objs, shot_active=True, strike_detected=False, contact_distance=scale.contact_distance)
    assert t.ball_id is None


def test_target_dropped_if_its_id_becomes_the_cue_ball(scale):
    t = TargetTracker()
    objs = [(0, 100.0, 100.0, "cueball"), (4, 115.0, 100.0, "ball")]
    t.update(objs, shot_active=True, strike_detected=True, contact_distance=scale.contact_distance)
    t.update([(4, 115.0, 100.0, "cueball")], shot_active=True, strike_detected=True,
             contact_distance=scale.contact_distance)
    assert t.ball_id is None
