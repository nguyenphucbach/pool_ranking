"""BallIdentity: learn each ball's color, match it every frame, count balls by identity."""
import cv2
import numpy as np

from game.identity import BallIdentity, ball_color, color_distance

CLOTH = (150, 120, 60)  # BGR
RED, YELLOW, GREEN, BLUE, WHITE = (40, 40, 220), (40, 220, 230), (60, 180, 40), (220, 80, 30), (240, 240, 240)
GOLD = (30, 180, 235)  # close to YELLOW
R = 10
COVERED = lambda tx, ty: False  # noqa: E731
BARE = lambda tx, ty: True  # noqa: E731
NO_MOUTH = lambda tx, ty: False  # noqa: E731


def scene(balls):
    """balls: [(bgr, (x, y))] -> frame, detection boxes, positions (identity mapping: image px = table px)."""
    frame = np.full((300, 600, 3), CLOTH, np.uint8)
    for bgr, (x, y) in balls:
        cv2.circle(frame, (x, y), R, bgr, -1)
    boxes = [(x - R, y - R, x + R, y + R, x, y, "ball", 0.9) for _, (x, y) in balls]
    return frame, boxes, [(float(x), float(y)) for _, (x, y) in balls]


def learned(balls):
    ident = BallIdentity()
    frame, boxes, pos = scene(balls)
    for f in range(ident.learn_frames):
        ident.try_learn(frame, boxes, pos, ok=True, frame_id=f)
    assert ident.ready
    return ident


FOUR = [(RED, (100, 100)), (YELLOW, (200, 100)), (GREEN, (300, 150)), (BLUE, (400, 200))]


def test_ball_color_reads_the_ball_not_the_cloth():
    frame, boxes, _ = scene([(RED, (100, 100))])
    red_lab = cv2.cvtColor(np.uint8([[RED]]), cv2.COLOR_BGR2LAB)[0, 0].astype(np.float32)
    assert color_distance(ball_color(frame, boxes[0][:4]), red_lab) < 5


def test_lightness_counts_half():
    assert color_distance([100, 128, 128], [140, 128, 128]) == 20.0
    assert color_distance([100, 128, 128], [100, 168, 128]) == 40.0


def test_learns_one_color_per_ball_after_holding(capsys):
    ident = BallIdentity()
    frame, boxes, pos = scene(FOUR)
    for f in range(ident.learn_frames - 1):
        ident.try_learn(frame, boxes, pos, ok=True, frame_id=f)
    assert not ident.ready
    ident.try_learn(frame, boxes, pos, ok=False, frame_id=50)  # a shot starts: the streak restarts
    for f in range(ident.learn_frames - 1):
        ident.try_learn(frame, boxes, pos, ok=True, frame_id=60 + f)
    assert not ident.ready
    ident.try_learn(frame, boxes, pos, ok=True, frame_id=99)
    assert ident.ready and len(ident.colors) == 4
    assert "[IDENTITY] learned 4 balls" in capsys.readouterr().out


def test_does_not_learn_two_balls_of_the_same_color():
    ident = BallIdentity()
    frame, boxes, pos = scene([(RED, (100, 100)), (RED, (300, 100))])
    for f in range(40):
        ident.try_learn(frame, boxes, pos, ok=True, frame_id=f)
    assert not ident.ready


def test_balls_keep_their_identity_when_they_move():
    ident = learned(FOUR)
    moved = [(BLUE, (120, 260)), (RED, (500, 50)), (GREEN, (310, 160)), (YELLOW, (50, 250))]
    frame, boxes, pos = scene(moved)
    assert ident.update(frame, boxes, pos, frame_id=20) == [3, 0, 2, 1]


def test_similar_colors_do_not_swap_while_the_balls_sit_still():
    ident = learned([(YELLOW, (100, 100)), (GOLD, (400, 100))])
    # Lighting pushes each 60% of the way toward the other's color: by color alone they would swap.
    mix = lambda a, b: tuple(int(0.4 * x + 0.6 * y) for x, y in zip(a, b))  # noqa: E731
    frame, boxes, pos = scene([(mix(YELLOW, GOLD), (100, 100)), (mix(GOLD, YELLOW), (400, 100))])
    assert ident.update(frame, boxes, pos, frame_id=20) == [0, 1]


def test_hidden_ball_stays_counted_while_its_spot_is_covered():
    ident = learned(FOUR)
    frame, boxes, pos = scene(FOUR[:3])  # blue hidden behind a player
    for f in range(20, 20 + ident.seen_frames + 5):
        ident.update(frame, boxes, pos, frame_id=f)
        n = ident.count_on_table(f, COVERED, NO_MOUTH)
    assert n == 4


def test_ball_gone_once_its_spot_shows_cloth_after_a_while(capsys):
    ident = learned(FOUR)
    frame, boxes, pos = scene(FOUR[:3])
    counts = []
    for f in range(20, 20 + ident.seen_frames + 5):
        ident.update(frame, boxes, pos, frame_id=f)
        counts.append(ident.count_on_table(f, BARE, NO_MOUTH))
    assert counts[0] == 4 and counts[-1] == 3  # a blurred, rolling ball is not dropped at once
    assert "gone" in capsys.readouterr().out


def test_touching_pair_seen_as_one_box_still_counts_both():
    ident = learned([(RED, (100, 100)), (GREEN, (300, 100))])
    # Green rolls up against red; YOLO gives one box centred between them, matched to red.
    frame = np.full((300, 600, 3), CLOTH, np.uint8)
    cv2.circle(frame, (100, 100), R, RED, -1)
    cv2.circle(frame, (120, 100), R, GREEN, -1)
    box = [(100 - R, 100 - R, 100 + R, 100 + R, 100, 100, "ball", 0.9)]
    ident.last_pos[1] = (120.0, 100.0)  # green was last matched where it stopped
    for f in range(20, 20 + ident.seen_frames + 5):
        ident.update(frame, box, [(100.0, 100.0)], frame_id=f)
        n = ident.count_on_table(f, COVERED, NO_MOUTH)
    assert n == 2


def test_another_ball_on_the_same_spot_explains_it():
    """A ball matched to another color on this ball's exact spot is what covers it: count it once."""
    ident = learned([(YELLOW, (100, 100)), (GOLD, (400, 100))])
    ident.last_seen[0] = 0  # yellow long unseen, last at (100, 100)
    frame, boxes, pos = scene([(GOLD, (100, 100))])
    ident.last_pos[1] = (100.0, 100.0)
    for f in range(40, 40 + ident.seen_frames + 2):
        ident.update(frame, boxes, pos, frame_id=f)
        n = ident.count_on_table(f, COVERED, NO_MOUTH)
    assert n == 1


def test_confirmed_pot_takes_the_ball_off_until_it_is_seen_again():
    ident = learned(FOUR)
    frame, boxes, pos = scene(FOUR[:3])
    ident.update(frame, boxes, pos, frame_id=20)
    ident.mark_potted((405.0, 205.0), frame_id=21, max_px=60.0)
    assert ident.count_on_table(21, COVERED, NO_MOUTH) == 3  # even though blue was seen moments ago
    frame, boxes, pos = scene(FOUR)
    ident.update(frame, boxes, pos, frame_id=30)
    assert ident.count_on_table(30, COVERED, NO_MOUTH) == 4  # it was a false pot


def test_rolling_ball_lost_in_a_pocket_mouth_is_gone_but_a_still_one_is_hidden():
    ident = learned([(RED, (100, 100)), (BLUE, (300, 100))])
    for f, x in enumerate(range(300, 380, 20), start=20):  # blue rolls toward a pocket
        frame, boxes, pos = scene([(RED, (100, 100)), (BLUE, (x, 100))])
        ident.update(frame, boxes, pos, frame_id=f)
    frame, boxes, pos = scene([(RED, (100, 100))])
    mouth = lambda tx, ty: tx > 330  # noqa: E731  blue's last spot and nothing else
    for f in range(30, 30 + ident.seen_frames + 2):
        ident.update(frame, boxes, pos, frame_id=f)
        n = ident.count_on_table(f, COVERED, mouth)
    assert n == 1
    still = learned([(RED, (100, 100)), (BLUE, (360, 100))])  # blue sits still at the same spot
    for f in range(20, 20 + still.seen_frames + 2):
        still.update(frame, boxes, pos, frame_id=f)
        n = still.count_on_table(f, COVERED, mouth)
    assert n == 2


def test_a_ball_missed_when_learning_is_added_later(capsys):
    ident = learned(FOUR[:3])
    frame, boxes, pos = scene(FOUR)
    for f in range(20, 20 + ident.learn_frames - 1):
        ident.update(frame, boxes, pos, frame_id=f, settled=True)
    assert len(ident.colors) == 3
    ident.update(frame, boxes, pos, frame_id=99, settled=True)
    assert len(ident.colors) == 4
    assert "[IDENTITY] added" in capsys.readouterr().out


def test_no_new_balls_are_added_during_a_shot_or_past_the_set_size():
    ident = learned(FOUR[:3])
    frame, boxes, pos = scene(FOUR)
    for f in range(20, 60):
        ident.update(frame, boxes, pos, frame_id=f, settled=False)
    assert len(ident.colors) == 3
    full = learned(FOUR)
    full.max_balls = 4
    frame, boxes, pos = scene(FOUR + [(WHITE, (500, 250))])
    for f in range(20, 60):
        full.update(frame, boxes, pos, frame_id=f, settled=True)
    assert len(full.colors) == 4


def test_reset_forgets_everything():
    ident = learned(FOUR)
    ident.reset()
    assert not ident.ready and ident.swatches() == []


def test_lost_a_known_ball_only_for_balls_seen_then_gone():
    ident = learned(FOUR)
    assert not ident.lost_a_known_ball
    frame, boxes, pos = scene(FOUR[:3])
    for f in range(20, 20 + ident.seen_frames + 2):
        ident.update(frame, boxes, pos, frame_id=f)
        ident.count_on_table(f, BARE, NO_MOUTH)
    assert ident.lost_a_known_ball  # blue vanished from a bare spot, no pot confirmed
    ident.mark_potted(ident.last_pos[3], frame_id=99, max_px=60.0)
    assert not ident.lost_a_known_ball  # explained by the pot


def test_a_still_ball_unseen_for_long_in_a_pocket_mouth_has_dropped():
    ident = learned([(RED, (100, 100)), (BLUE, (560, 30))])  # blue sits in a pocket mouth
    frame, boxes, pos = scene([(RED, (100, 100))])
    mouth = lambda tx, ty: tx > 500  # noqa: E731
    counts = []
    for f in range(20, 20 + ident.mouth_max_unseen + 5):
        ident.update(frame, boxes, pos, frame_id=f)
        counts.append(ident.count_on_table(f, COVERED, mouth))
    assert counts[ident.seen_frames + 5] == 2 and counts[-1] == 1
