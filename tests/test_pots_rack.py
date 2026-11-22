"""PotDetector and RackDetector."""
from game.motion import BallMotion
from game.pots import PotDetector, nearest_pocket
from game.rack import RackDetector

FAR = (9, 500.0, 250.0, "ball")  # a ball that never moves, mid-table
BARE = lambda tx, ty: True  # noqa: E731  every spot shows cloth
COVERED = lambda tx, ty: False  # noqa: E731  every spot is covered (e.g. a player in front)


class Table:
    """Runs pots + motion in the same order as Pipeline.process_frame."""

    def __init__(self, scale, shot_active=True, in_window=True, spot_is_bare=None):
        self.scale = scale
        self.spot_is_bare = spot_is_bare
        self.motion = BallMotion()
        self.pots = PotDetector(30.0, self.motion, scale)
        self.shot_active = shot_active
        self.in_window = in_window
        self.frame_id = 0
        self.potted_log = []

    def step(self, objects):
        self.frame_id += 1
        ids = {o[0] for o in objects}
        self.pots.update_presence(objects, ids, self.shot_active, self.scale)
        self.pots.check_undo(objects, self.frame_id)
        self.motion.clear_frame()
        self.motion.update(objects, ids, {}, threshold=2.0)
        newly = self.pots.update_pots(objects, ids, shot_active=self.shot_active, in_shot_window=self.in_window,
                                      scale=self.scale, frame_id=self.frame_id, spot_is_bare=self.spot_is_bare)
        self.potted_log += newly
        return newly


def roll_into_bottom_right_and_vanish(t, missing_frames):
    for k in range(3):  # 950,450 -> 970,470 heading to the (1000, 500) pocket
        t.step([(3, 950.0 + 10 * k, 450.0 + 10 * k, "ball"), FAR])
    for _ in range(missing_frames):
        t.step([FAR])


def test_nearest_pocket():
    d, p = nearest_pocket(990.0, 495.0)
    assert p == (1000.0, 500.0)
    assert round(d, 2) == 11.18
    assert nearest_pocket(500.0, 10.0)[1] == (500.0, 0.0)  # side pocket


def test_occlusion_pot(scale, capsys):
    t = Table(scale)
    roll_into_bottom_right_and_vanish(t, t.pots.occlusion_min_frames)
    assert t.potted_log == [3]
    assert t.pots.potted == {3}
    assert "[POCKET] Ball 3" in capsys.readouterr().out


def test_fast_ball_vanishing_short_of_the_pocket_is_potted(scale):
    """Motion blur: YOLO loses a fast ball ~100 px before the pocket; it still counts if it was heading there."""
    t = Table(scale)
    for k in range(3):  # 870,370 -> 910,410, straight at (1000, 500); last seen ~127 px out
        t.step([(3, 870.0 + 20 * k, 370.0 + 20 * k, "ball"), FAR])
    for _ in range(t.pots.occlusion_min_frames):
        t.step([FAR])
    assert t.potted_log == [3]


def test_fast_ball_vanishing_near_a_pocket_but_heading_past_it_is_not_potted(scale):
    t = Table(scale)
    for k in range(3):  # along the bottom rail toward the middle of the table, away from (1000, 500)
        t.step([(3, 930.0 - 20 * k, 470.0, "ball"), FAR])
    for _ in range(40):
        t.step([FAR])
    assert t.potted_log == []


def test_ball_lost_beyond_pocket_reach_is_not_potted(scale):
    t = Table(scale)
    for k in range(3):  # heading at (1000, 500) but last seen ~170 px out
        t.step([(3, 820.0 + 20 * k, 330.0 + 20 * k, "ball"), FAR])
    for _ in range(40):
        t.step([FAR])
    assert t.potted_log == []


def test_occlusion_needs_enough_missing_frames(scale):
    t = Table(scale)
    roll_into_bottom_right_and_vanish(t, t.pots.occlusion_min_frames - 1)
    assert t.potted_log == []


def test_no_pot_outside_shot_window(scale):
    t = Table(scale, in_window=False)
    roll_into_bottom_right_and_vanish(t, 40)
    assert t.potted_log == []


def test_ball_moving_away_from_pocket_is_not_potted(scale):
    t = Table(scale)
    for k in range(3):  # 985,485 -> 975,475: still inside pocket range, but rolling away from it
        t.step([(3, 985.0 - 5 * k, 485.0 - 5 * k, "ball"), FAR])
    for _ in range(40):
        t.step([FAR])
    assert t.potted_log == []


NEAR_POCKET = (4, 940.0, 450.0, "ball")  # ~78 px from (1000, 500): beyond pocket_radius, within reach


def sit_then_vanish(t, missing_frames, ball=NEAR_POCKET, others=(FAR,)):
    """A still ball next to a pocket drops between two processed frames: never seen moving."""
    for _ in range(5):
        t.step([ball, *others])
    for _ in range(missing_frames):
        t.step(list(others))


def test_still_ball_next_to_a_pocket_that_vanishes_is_potted(scale, capsys):
    t = Table(scale, spot_is_bare=BARE)
    sit_then_vanish(t, t.pots.vanish_min_frames)
    assert t.potted_log == [4]
    assert "(vanished)" in capsys.readouterr().out


def test_vanish_needs_enough_missing_frames(scale):
    t = Table(scale, spot_is_bare=BARE)
    sit_then_vanish(t, t.pots.vanish_min_frames - 1)
    assert t.potted_log == []


def test_vanished_ball_whose_spot_is_covered_is_not_potted(scale):
    """A player stands over the ball: hidden, not potted."""
    t = Table(scale, spot_is_bare=COVERED)
    sit_then_vanish(t, t.pots.occlusion_min_frames - 1)
    assert t.potted_log == []


def test_vanished_ball_is_not_potted_if_a_new_ball_shows_up(scale):
    """It may have rolled on and been picked up again under a new id."""
    t = Table(scale, spot_is_bare=BARE)
    for _ in range(5):
        t.step([NEAR_POCKET, FAR])
    t.step([FAR])
    for _ in range(t.pots.occlusion_min_frames - 2):
        t.step([FAR, (12, 700.0, 300.0, "ball")])
    assert t.potted_log == []


def test_vanish_is_blocked_by_a_new_ball_even_if_it_goes_away_again(scale):
    t = Table(scale, spot_is_bare=BARE)
    for _ in range(5):
        t.step([NEAR_POCKET, FAR])
    t.step([FAR, (12, 700.0, 300.0, "ball")])  # a new id flashes up once
    for _ in range(t.pots.occlusion_min_frames - 2):
        t.step([FAR])
    assert t.potted_log == []


def test_an_old_loss_is_not_potted_later_by_the_vanish_rule(scale):
    """The spot only shows cloth long after the loss (e.g. a player stood there): too late to call it a pot."""
    spot = {"bare": False}
    t = Table(scale, spot_is_bare=lambda tx, ty: spot["bare"])
    sit_then_vanish(t, t.pots.vanish_max_frames)
    spot["bare"] = True
    for _ in range(10):
        t.step([FAR])
    assert t.potted_log == []


def test_vanish_rule_needs_a_shot_and_a_pocket(scale):
    idle = Table(scale, shot_active=False, spot_is_bare=BARE)
    sit_then_vanish(idle, idle.pots.occlusion_min_frames - 1)
    assert idle.potted_log == []
    mid = Table(scale, spot_is_bare=BARE)
    sit_then_vanish(mid, mid.pots.occlusion_min_frames - 1, ball=(4, 600.0, 250.0, "ball"))
    assert mid.potted_log == []


def test_vanish_rule_is_off_without_a_cloth_check(scale):
    t = Table(scale)
    sit_then_vanish(t, t.pots.occlusion_min_frames - 1)
    assert t.potted_log == []


def test_pocket_zone_pot(scale):
    """A visible ball sitting deep in a pocket for long enough is potted (only during a shot)."""
    t = Table(scale)
    for _ in range(30):
        t.step([(5, 12.0, 12.0, "ball"), FAR])
        if t.potted_log:
            break
    assert t.potted_log == [5]


def test_pocket_zone_ignored_when_idle(scale):
    t = Table(scale, shot_active=False)
    for _ in range(30):
        t.step([(5, 12.0, 12.0, "ball"), FAR])
    assert t.potted_log == []


def test_pot_undo_when_ball_reappears(scale, capsys):
    t = Table(scale)
    roll_into_bottom_right_and_vanish(t, t.pots.occlusion_min_frames)
    assert t.pots.potted == {3}
    t.step([(7, 975.0, 475.0, "ball"), FAR])  # same spot, new id from the tracker
    assert t.pots.potted == set()
    assert "[POT UNDO] track_id=3" in capsys.readouterr().out


def test_new_rack_clears_pots(scale):
    t = Table(scale)
    roll_into_bottom_right_and_vanish(t, t.pots.occlusion_min_frames)
    t.pots.new_rack()
    assert t.pots.potted == set() and t.pots.recently_potted == {} and t.pots.missing_frames == {}


def test_count_includes_the_cue_ball(scale):
    t = Table(scale)
    objs = [(1, 300.0, 250.0, "ball"), (2, 400.0, 250.0, "ball"), (0, 600.0, 250.0, "cueball")]
    assert t.pots.count_balls_on_table(objs, BARE, scale) == 3


def test_hidden_balls_stay_counted_while_their_spot_is_covered(scale):
    """A player walks in front of the camera: every ball behind them, still or moving, stays on the count."""
    t = Table(scale)  # during a shot
    still, mover = (1, 300.0, 250.0, "ball"), (2, 600.0, 250.0, "ball")
    t.step([still, mover])
    t.step([still, (2, 620.0, 250.0, "ball")])  # ball 2 is rolling
    t.step([])                                  # both hidden
    assert t.pots.count_balls_on_table([], COVERED, scale) == 2


def test_hidden_ball_in_a_pocket_mouth_is_not_counted(scale):
    """A pocket mouth is dark, so it never looks like bare cloth: a ball lost there must not count forever."""
    t = Table(scale, shot_active=False)
    t.step([(1, 437.0, 22.0, "ball")])  # at the mouth of the (500, 0) side pocket
    t.step([])
    assert t.pots.count_balls_on_table([], COVERED, scale) == 0


def test_reset_does_not_bring_old_ids_back_as_hidden(scale):
    t = Table(scale, shot_active=False)
    t.step([(1, 300.0, 250.0, "ball")])
    t.pots.new_rack()
    t.step([(2, 600.0, 250.0, "ball")])
    t.step([(2, 600.0, 250.0, "ball")])
    assert t.pots.count_balls_on_table([(2, 600.0, 250.0, "ball")], COVERED, scale) == 1


def test_scratched_cue_ball_is_never_potted(scale):
    t = Table(scale)
    for k in range(3):
        t.step([(0, 950.0 + 10 * k, 450.0 + 10 * k, "cueball"), FAR])
    for _ in range(40):
        t.step([FAR])
    assert t.potted_log == []


def test_hidden_ball_whose_spot_shows_cloth_is_not_counted(scale):
    """The cloth is visible where the ball was: it rolled on or was potted, so it is not on the count there."""
    t = Table(scale)
    t.step([(1, 300.0, 250.0, "ball")])
    t.step([])
    assert t.pots.count_balls_on_table([], BARE, scale) == 0


def test_hidden_ball_seen_again_under_a_new_id_is_counted_once(scale):
    t = Table(scale)
    t.step([(1, 300.0, 250.0, "ball"), (5, 302.0, 252.0, "ball")])  # two stale ids for one ball
    t.step([])
    assert t.pots.count_balls_on_table([], COVERED, scale) == 1
    assert t.pots.count_balls_on_table([(8, 301.0, 250.0, "ball")], COVERED, scale) == 1


def test_potted_ball_is_not_counted_as_hidden(scale):
    t = Table(scale)
    roll_into_bottom_right_and_vanish(t, t.pots.occlusion_min_frames)
    assert t.pots.potted == {3}
    assert t.pots.count_balls_on_table([FAR], COVERED, scale) == 1


def rack_objects(n=15, cx=700.0, cy=250.0):
    objs = [(0, 200.0, 250.0, "cueball")]
    k = 1
    for row in range(5):
        for j in range(row + 1):
            if k > n:
                break
            objs.append((k, cx + row * 20.0, cy + (j - row / 2) * 22.0, "ball"))
            k += 1
    return objs


def test_rack_detected_once(scale, capsys):
    r = RackDetector()
    objs = rack_objects()
    still = {tid: 0.0 for tid, *_ in objs}
    hits = [r.update(objs, still, scale, f) for f in range(1, 40)]
    assert hits.count(True) == 1
    assert hits.index(True) == r.confirm_frames - 1
    assert "[NEW RACK]" in capsys.readouterr().out


def test_spread_or_moving_balls_are_not_a_rack(scale):
    r = RackDetector()
    spread = [(i, 50.0 + 90 * i, 250.0, "ball") for i in range(1, 12)]
    assert not any(r.update(spread, {}, scale, f) for f in range(40))
    objs = rack_objects()
    moving = {tid: 10.0 for tid, *_ in objs}
    assert not any(r.update(objs, moving, scale, f) for f in range(40))


def test_too_few_balls_is_not_a_rack(scale):
    r = RackDetector()
    objs = rack_objects(n=r.min_ball_count - 1)
    assert not any(r.update(objs, {}, scale, f) for f in range(40))
