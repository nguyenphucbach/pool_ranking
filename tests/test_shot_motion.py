"""ShotStateMachine and BallMotion."""
from game.motion import BallMotion
from game.shot import ShotStateMachine


def still_balls(n=6, dx=0.0):
    return [(i, 100.0 + 120 * i + dx, 250.0, "ball") for i in range(n)]


def run(shot, frames, scale, start_frame=1):
    events = []
    for k, objs in enumerate(frames):
        events.append(shot.update(objs, scale, start_frame + k))
    return events


def test_still_table_never_starts_a_shot(scale):
    shot = ShotStateMachine(fps=30)
    assert run(shot, [still_balls()] * 30, scale) == [None] * 30
    assert shot.state == "IDLE" and not shot.active


def test_fast_ball_starts_then_settles_to_end(scale):
    shot = ShotStateMachine(fps=30)
    frames = [still_balls()] * 5
    moved = still_balls()
    moved[0] = (0, 100.0 + 20.0, 250.0, "ball")  # ball 0 jumps 20 px
    frames.append(moved)
    events = run(shot, frames, scale)
    assert events[-1] == "start"
    assert shot.active and shot.total_shots == 1

    # Settle: still frames until the shot ends (needs more than still_end_frames)
    settle = run(shot, [moved] * (shot.still_end_frames + 1), scale, start_frame=7)
    assert settle[:-1] == [None] * shot.still_end_frames
    assert settle[-1] == "end"
    assert shot.state == "IDLE" and shot.end_frame == 7 + shot.still_end_frames


def test_camera_pan_is_not_a_shot(scale):
    """Every ball moving by the same amount = camera motion, subtracted out."""
    shot = ShotStateMachine(fps=30)
    # A quiet table first (so the adaptive noise level is low), then a sudden 10 px pan.
    frames = [still_balls()] * 10 + [still_balls(dx=10.0 * k) for k in range(1, 6)]
    assert "start" not in run(shot, frames, scale)


def test_grace_window_after_shot(scale):
    shot = ShotStateMachine(fps=30)
    shot.end_frame = 100
    assert shot.in_window(100 + shot.grace_frames)
    assert not shot.in_window(101 + shot.grace_frames)


def test_scene_cut_reset_returns_to_idle(scale):
    shot = ShotStateMachine(fps=30)
    shot.state, shot.active, shot.still_frames = "ACTIVE", True, 4
    shot.reset()
    assert shot.state == "IDLE" and not shot.active and shot.still_frames == 0


def test_motion_flags_new_and_fast_balls():
    m = BallMotion()
    objs = [(1, 100.0, 100.0, "ball"), (2, 300.0, 100.0, "ball")]
    assert m.update(objs, {1, 2}, {}, threshold=2.0) == {1, 2}  # first sighting counts as moving

    m.clear_frame()
    objs = [(1, 100.5, 100.0, "ball"), (2, 310.0, 100.0, "ball")]
    assert m.update(objs, {1, 2}, {}, threshold=2.0) == {2}
    assert m.prev_velocities[2] == (10.0, 0.0)
    assert m.last_seen_moving == {1: False, 2: True}
    assert m.last_frame_move[1] == 0.5


def test_motion_prefers_camera_compensated_step():
    m = BallMotion()
    m.update([(1, 0.0, 0.0, "ball")], {1}, {}, threshold=2.0)
    # Raw step is 10 px but the shot machine says the relative motion is 0 (pan).
    moving = m.update([(1, 10.0, 0.0, "ball")], {1}, {1: 0.0}, threshold=2.0)
    assert moving == set()
    assert m.prev_velocities[1] == (10.0, 0.0)  # velocity stays raw


def test_motion_forget():
    m = BallMotion()
    m.update([(1, 0.0, 0.0, "ball")], {1}, {}, threshold=2.0)
    m.forget(1)
    assert 1 not in m.prev_positions and 1 not in m.prev_velocities and 1 not in m.last_seen_moving


def test_motion_ignores_a_stale_previous_position():
    """A ball id unseen for many frames must not get a velocity from where it was long ago."""
    from game.motion import BallMotion
    m = BallMotion()
    m.update([(2, 437.0, 22.0, "ball")], {2}, {}, threshold=2.0)
    for _ in range(m.max_gap_frames + 1):
        m.update([], set(), {}, threshold=2.0)
    m.update([(2, 423.0, 54.0, "ball")], {2}, {}, threshold=2.0)
    assert m.prev_velocities[2] == (0.0, 0.0)


def test_motion_velocity_over_a_short_gap_is_per_frame():
    from game.motion import BallMotion
    m = BallMotion()
    m.update([(2, 100.0, 100.0, "ball")], {2}, {}, threshold=2.0)
    m.update([], set(), {}, threshold=2.0)
    m.update([(2, 120.0, 100.0, "ball")], {2}, {}, threshold=2.0)
    assert m.prev_velocities[2] == (10.0, 0.0)
