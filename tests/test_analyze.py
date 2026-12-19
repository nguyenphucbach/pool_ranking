"""offline.analyze: segments, chains and pots from synthetic recordings."""
import numpy as np

from offline import analyze as A

YELLOW, GOLD = (190, 135, 200), (200, 130, 205)  # look-alikes (two yellow balls)
BLUE, BLACK, RED, GREEN, WHITE = (70, 146, 86), (33, 129, 124), (120, 187, 165), (155, 82, 152), (250, 126, 131)


def recording(balls, frames, events=None):
    """balls: [(color, [(track id, first frame, last frame, (x, y)), ...]), ...] -> recorded frames (stride 2)."""
    out = []
    for f in frames:
        fr = {"f": f, "balls": [], "tracks": [], "shot": 0, "events": (events or {}).get(f, [])}
        for color, spans in balls:
            for tid, f0, f1, (x, y) in spans:
                if f0 <= f <= f1:
                    label = "cueball" if color == WHITE else "ball"
                    fr["balls"].append([x, y, 0, 0, 10, 10, label, 0.9, *color])
                    fr["tracks"].append([tid, x, y, label])
        out.append(fr)
    return out


def obs(f, pos, color):
    return (f, pos, color, False)


def test_a_track_is_split_where_its_id_jumps_or_moves_onto_another_color():
    seq = [obs(f, (100.0, 100.0), YELLOW) for f in range(0, 40, 2)]
    seq += [obs(f, (100.0, 100.0), GREEN) for f in range(40, 60, 2)]  # same spot, other ball
    seq += [obs(f, (600.0, 300.0), GREEN) for f in range(60, 80, 2)]  # jump
    parts = A._split_hops(seq)
    assert [(p[0][0], p[-1][0]) for p in parts] == [(0, 38), (40, 58), (60, 78)]


def test_a_ball_given_a_new_id_is_one_ball():
    frames = recording([(RED, [(1, 0, 100, (200, 200)), (7, 160, 400, (700, 300))])], range(0, 402, 2))
    balls = A.chains(A.segments(frames, 0, 1000), at=10)
    assert len(balls) == 1 and [s["id"] for s in balls[0]] == [1, 7]


def test_look_alike_balls_seen_together_never_merge_and_the_pot_is_timed_right():
    # yellow is potted at 300; gold moves at 500 and gets a new id: it must continue gold, not yellow
    frames = recording([(YELLOW, [(1, 0, 300, (200, 200))]),
                        (GOLD, [(2, 0, 500, (600, 200)), (3, 520, 900, (800, 400))])], range(0, 902, 2))
    balls = A.chains(A.segments(frames, 0, 1000), at=10)
    ends = sorted(c[-1]["t1"] for c in balls)
    assert ends == [300, 900]


def test_a_new_id_right_where_a_ball_was_just_lost_continues_it_even_if_it_looks_like_another():
    # the blue ball rolls into a rail's shadow and looks black; the black ball was potted long before
    frames = recording([(BLACK, [(1, 0, 100, (900, 60))]),
                        (BLUE, [(2, 0, 400, (110, 245))]),
                        (BLACK, [(3, 430, 900, (112, 244))])], range(0, 902, 2))
    balls = A.chains(A.segments(frames, 0, 1000), at=10)
    blue = next(c for c in balls if c[0]["id"] == 2)
    assert [s["id"] for s in blue] == [2, 3]


def test_a_new_id_starting_a_moment_before_the_old_one_ends_continues_the_ball():
    frames = recording([(GREEN, [(1, 0, 500, (868, 158)), (2, 496, 900, (827, 231))])], range(0, 902, 2))
    balls = A.chains(A.segments(frames, 0, 1000), at=10)
    assert len(balls) == 1 and [s["id"] for s in balls[0]] == [1, 2]


def test_a_ball_seen_merged_with_the_cue_ball_is_continued_by_a_new_id_in_its_own_color():
    # the cue ball stops against the blue ball: one box for both, its color a mix that drifts lighter; the cue ball
    # is shot away and the blue ball, seen alone again right there, gets a new id
    blue, mix, lighter = (122, 156, 55), (156, 130, 81), (190, 120, 95)
    frames = recording([(blue, [(1, 0, 100, (930, 102))]), (mix, [(1, 102, 400, (930, 102))]),
                        (lighter, [(1, 402, 500, (930, 102))]), (blue, [(2, 506, 900, (936, 108))])],
                       range(0, 902, 2))
    balls = A.chains(A.segments(frames, 0, 1000), at=10)
    assert len(balls) == 1 and balls[0][-1]["id"] == 2 and balls[0][-1]["t1"] == 900


def test_a_striped_ball_turning_its_dark_side_up_keeps_its_id_and_is_one_ball():
    # the yellow-striped 9 rolls and shows mostly black: its id carries on in a color no ball has, so no pot
    frames = recording([(YELLOW, [(6, 0, 288, (300, 150))]), (BLACK, [(6, 290, 900, (304, 152))]),
                        (RED, [(1, 0, 900, (700, 300))])], range(0, 902, 2))
    balls = A.chains(A.segments(frames, 0, 1000), at=10)
    assert len(balls) == 2 and [s["id"] for s in balls[0]] == [6, 6] and balls[0][-1]["t1"] == 900


def test_the_cue_ball_labelled_an_object_ball_for_a_while_is_not_a_ball_of_its_own():
    # the cue ball rests against an object ball and YOLO calls it a ball under a new id; that id ends later
    # (colors from a recording: a cue ball this dim is told apart by its label only)
    frames = recording([(RED, [(2, 0, 900, (230, 255))])], range(0, 902, 2))
    for fr in frames:
        for f0, f1, tid, label, color in ((0, 200, 1, "cueball", (192, 120, 155)), (300, 600, 3, "ball", (186, 123, 153))):
            if f0 <= fr["f"] <= f1:
                fr["balls"].append([250, 271, 0, 0, 10, 10, label, 0.9, *color])
                fr["tracks"].append([tid, 250, 271, label])
    balls = A.chains(A.segments(frames, 0, 1000), at=10)
    assert len(balls) == 2 and next(c for c in balls if c[0]["cue"])[-1]["id"] == 3


def test_analyze_finds_the_pots_and_ignores_balls_put_back_for_the_next_rack():
    racked = [(RED, [(90 + k, 900, 1008, (300 + 22 * k, 250))]) for k in range(5)]  # YOLO sees 5 balls of the rack
    spread = [(c, [(10 + k, 1010, 1100, (300 + 40 * k, 250))]) for k, c in enumerate([YELLOW] * 4 + [RED] * 4)]
    balls = racked + spread + [
        (BLUE, [(1, 1010, 3000, (200, 100)), (40, 8500, 8990, (300, 300))]),   # potted at 3000, put back at 8500
        (GOLD, [(5, 1010, 4000, (100, 450)), (42, 8520, 8990, (330, 300))]),   # potted at 4000, put back at 8520
        (GREEN, [(2, 1010, 5000, (500, 40)), (41, 8400, 8990, (510, 45))]),    # potted at 5000, put back by its pocket
        (BLACK, [(3, 1010, 8990, (700, 300))]),                                # still on the table
        (WHITE, [(4, 1010, 8990, (800, 200))]),
    ]
    racks = A.analyze(recording(balls, range(900, 9002, 2)))
    assert len(racks) == 1  # the 108 racked frames before the break are no rack of their own
    rack = racks[0]
    assert rack["break"] == 1010 and rack["end"] == 8500
    assert [p["frame"] for p in rack["pots"] if p["frame"] > 1100] == [3000, 4000, 5000]


def counts(spec):
    """[(first frame, last frame, n balls), ...] -> frames with n anonymous detections (stride 2)."""
    out = []
    for f0, f1, n in spec:
        for f in range(f0, f1 + 1, 2):
            out.append({"f": f, "balls": [[100 + 40 * k, 250, 0, 0, 10, 10, "ball", 0.9, *RED] for k in range(n)],
                        "tracks": [], "shot": 0, "events": []})
    return out


def test_a_break_is_a_packed_rack_then_many_balls_at_once():
    rack = [{"f": f, "balls": [[300 + 20 * k, 250, 0, 0, 10, 10, "ball", 0.9, *RED] for k in range(5)],
             "tracks": [], "shot": 0, "events": []} for f in range(0, 100, 2)]
    assert A.find_breaks(rack + counts([(100, 300, 11)])) == [100]
    # a player stepping away from in front of the balls also shows many balls at once, but no rack before
    assert A.find_breaks(counts([(0, 98, 3), (100, 300, 11)])) == []


def test_the_valley_is_where_the_table_held_fewest_balls_before_re_racking():
    frames = counts([(0, 2000, 10), (2002, 4000, 6), (4002, 6000, 2), (6002, 6300, 0), (6302, 7000, 8)])
    v = A.find_valley(frames)
    assert 5800 <= v <= 6400
    # the video ends mid-rack: no rise, no valley
    assert A.find_valley(counts([(0, 2000, 10), (2002, 4000, 6)])) is None
    # balls put back for the next rack, then the table hidden (no ball at all, not even the cue ball) while racking
    hidden = counts([(0, 2000, 10), (2002, 4000, 2), (4002, 4400, 8), (4402, 7000, 0), (7002, 7100, 2)])
    assert 3600 <= A.find_valley(hidden) <= 4400


def test_a_ball_hanging_in_a_pocket_jaw_is_still_on_the_table():
    seg = {"t1": 1000, "p1": (975.0, 470.0), "color": np.array(GREEN, np.float32)}
    jaw = [{"f": f, "edge": [[985.0, 488.0, 0, 0, 10, 10, "ball", 0.9, *GREEN]]} for f in range(1002, 1600, 2)]
    assert A._still_at_edge(seg, jaw) == 1598
    other = [{"f": f, "edge": [[985.0, 488.0, 0, 0, 10, 10, "ball", 0.9, *RED]]} for f in range(1002, 1600, 2)]
    assert A._still_at_edge(seg, other) == 1000


def test_balls_that_swap_ids_in_a_collision_keep_their_own_colors():
    # right after the break the brown ball is blurred dark, close to black; the two collide and swap ids
    brown_blur, brown = (79, 132, 140), (103, 132, 144)
    frames = recording([(brown_blur, [(1, 0, 400, (300, 300))]), (brown, [(2, 402, 900, (305, 300))]),
                        (BLACK, [(2, 0, 400, (330, 300)), (1, 402, 900, (335, 300))])], range(0, 902, 2))
    balls = A.chains(A.segments(frames, 0, 1000), at=10)
    by_first = {c[0]["id"]: [s["id"] for s in c] for c in balls}
    assert by_first == {1: [1, 2], 2: [2, 1]}


def test_a_ball_keeping_its_id_while_hidden_along_the_far_rail_is_one_ball():
    # the tracker keeps the id across 40 frames and 237 px; far away the ball also looks lighter
    frames = recording([((123, 158, 161), [(5, 0, 2500, (600, 20))]),
                        ((143, 178, 173), [(5, 2540, 2900, (837, 20))])], range(0, 2902, 2))
    balls = A.chains(A.segments(frames, 0, 3000), at=10)
    assert len(balls) == 1 and balls[0][-1]["t1"] == 2900


def test_frames_from_another_camera_do_not_match_the_main_view():
    from offline.record import view_match
    rng = np.random.default_rng(0)
    ref = rng.integers(0, 255, (36, 64)).astype(np.int16)
    player = ref.copy()
    player[:, :20] = 0  # a player in front hides a third of the picture
    other = rng.integers(0, 255, (36, 64)).astype(np.int16)
    assert view_match(ref, ref) == 1.0 and view_match(player, ref) > 0.6 > view_match(other, ref)


def packed(f0, f1, n=9):
    """Frames with n object balls racked tight (all of them seen) and the cue ball away."""
    return [{"f": f, "balls": [[300 + 10 * k, 250 + 5 * (k % 3), 0, 0, 10, 10, "ball", 0.9, *RED] for k in range(n)]
             + [[800, 250, 0, 0, 10, 10, "cueball", 0.9, *WHITE]], "tracks": [], "shot": 0, "events": []}
            for f in range(f0, f1 + 1, 2)]


def scattered(f0, f1, n):
    """Frames with n object balls spread over the table."""
    return [{"f": f, "balls": [[100 + 90 * k, 100 + 60 * (k % 4), 0, 0, 10, 10, "ball", 0.9, *RED] for k in range(n)],
             "tracks": [], "shot": 0, "events": []} for f in range(f0, f1 + 1, 2)]


def test_a_rack_close_to_the_camera_is_not_a_break_until_its_balls_leave_it():
    # YOLO sees all 9 racked balls and the cue ball: 10 balls, still racked
    assert A.find_breaks(packed(0, 300)) == []
    assert A.find_breaks(packed(0, 300) + scattered(302, 500, 9)) == [302]


def test_a_break_shown_from_another_camera_is_found_when_the_main_camera_comes_back():
    # the main camera shows the racked table, cuts away for the break, and comes back to the balls spread
    assert A.find_breaks(packed(0, 300) + scattered(480, 700, 8)) == [480]


def test_a_break_while_the_recording_shows_no_balls_is_found_when_they_are_seen_again():
    # the recording goes on while the broadcast shows the player (no balls; one seen a moment), then the spread
    away = counts([(302, 1000, 0), (1002, 1010, 1), (1012, 1800, 0)])
    assert A.find_breaks(packed(0, 300) + away + scattered(1802, 2000, 8)) == [1802]
    # gone longer than AWAY_MAX: the balls seen again are not taken for a break
    assert A.find_breaks(packed(0, 300) + counts([(302, 302 + A.AWAY_MAX + 100, 0)])
                         + scattered(404 + A.AWAY_MAX, 4000 + A.AWAY_MAX, 8)) == []


def test_a_rack_hidden_by_the_referee_until_the_break_is_broken_when_the_balls_spread():
    # the last balls are gathered, the table shows none while the rack is made behind the referee, then the spread
    hidden = counts([(0, 2000, 6), (2002, 2400, 1), (2402, 3200, 0)])
    assert A.find_breaks(hidden + counts([(3202, 5000, 8)])) == [3202]
    # balls laid out to be racked, then gathered out of sight again: no break
    assert A.find_breaks(hidden + counts([(3202, 3500, 8), (3502, 5000, 0)])) == []
    # the first frames after the break: few balls seen, or the balls still close together, for a moment
    assert A.find_breaks(hidden + counts([(3202, 3202, 3), (3204, 3206, 0), (3208, 5000, 8)])) == [3202]


def test_the_rack_was_hidden_from_where_the_table_first_looked_empty_before_the_break():
    frames = counts([(0, 1000, 6), (1002, 2000, 0), (2002, 2030, 4), (2032, 3000, 1)])  # a moment of balls carried
    assert A._hidden_since(frames, 3002) == 1002
    assert A._hidden_since(counts([(0, 1000, 6), (1002, 1200, 0)]), 1202) is None  # too short to be a hidden rack


def test_one_ball_left_away_from_the_rack_does_not_undo_it():
    aside = [dict(fr, balls=fr["balls"] + [[700, 450, 0, 0, 10, 10, "ball", 0.9, *RED]]) for fr in packed(0, 300)]
    assert A.find_breaks(aside + scattered(302, 500, 9)) == [302]


def test_a_break_followed_by_another_within_short_rack_seconds_was_none():
    # spread, racked again, broken again 2500 frames later (42 s at 60 fps, 83 s at 30 fps)
    frames = packed(0, 300) + scattered(302, 2000, 9) + packed(2002, 2800) + scattered(2802, 4500, 9)
    assert A.find_breaks(frames) == [302, 2802]
    assert A.find_breaks(frames, fps=60) == [2802]
    assert A.find_breaks(frames, fps=30) == [302, 2802]


def test_a_rack_ends_where_the_camera_cut_away_if_it_comes_back_to_the_next_rack():
    frames = counts([(0, 1000, 5)]) + packed(1600, 1800)  # re-racked while another camera was on
    assert A._rerack_off_camera(frames, 0, 2000) == 1001
    assert A._rerack_off_camera(counts([(0, 1000, 5)]) + scattered(1600, 1800, 5), 0, 2000) is None


def test_re_racking_starts_when_a_ball_hanging_in_a_jaw_is_picked_up():
    # the ball is seen again right where it was (in the jaw) and carried off; another ball is put back later
    def seg(t0, t1, p0, p1):
        return {"cue": False, "t0": t0, "t1": t1, "p0": p0, "p1": p1}
    jaw = [seg(100, 1000, (477, 22), (477, 22)), seg(5000, 5020, (477, 22), (398, 92))]
    potted = [seg(100, 2000, (100, 100), (100, 100)), seg(5100, 5300, (300, 300), (300, 300))]
    assert A.find_rack_end([jaw, potted], 6000, valley=5200) == 5000


def test_balls_first_seen_near_the_end_of_a_rack_the_video_started_in_are_put_back():
    def seg(t0, t1, p):
        return {"cue": False, "t0": t0, "t1": t1, "p0": p, "p1": p}
    still = [seg(2, 2000, (300, 300))]
    new = [[seg(948, 1120, (500, 440))], [seg(988, 1092, (930, 440))]]  # potted before the video, put back
    assert A.find_rack_end([still] + new, 2000, valley=800, at=2) == 948
    assert A.find_rack_end([still] + new, 2000, valley=800) == 800 + A.VALLEY_WINDOW  # without `at`: no return, the valley's end


def test_balls_potted_right_after_the_break_are_the_breaks_result_and_unseen_ones_are_counted():
    racked = [(RED, [(90 + k, 900, 1008, (300 + 22 * k, 250))]) for k in range(5)]
    spread = [(c, [(10 + k, 1010, 1100, (300 + 40 * k, 250))]) for k, c in enumerate([YELLOW] * 4 + [RED] * 4)]
    frames = recording(racked + spread + [
        (BLUE, [(1, 1010, 3000, (200, 100)), (40, 8500, 8990, (300, 300))]),
        (GOLD, [(5, 1010, 4000, (100, 450)), (42, 8520, 8990, (330, 300))]),
        (GREEN, [(2, 1010, 5000, (500, 40)), (41, 8400, 8990, (510, 45))]),
        (BLACK, [(3, 1010, 8990, (700, 300))]),
        (WHITE, [(4, 1010, 8990, (800, 200))]),
    ], range(900, 9002, 2))
    rack = A.analyze(frames)[0]
    assert [(p["frame"], p["on_break"]) for p in rack["pots"] if p["frame"] > 1100] == [
        (3000, False), (4000, False), (5000, False)]
    assert all(p["on_break"] for p in rack["pots"] if p["frame"] <= 1100)
    # a full rack has one object ball more than were ever seen after the break: it went down on the break, off camera
    extra = [p for p in A.analyze(frames, rack_balls=rack["balls"])[0]["pots"] if p["pos"] is None]
    assert [(p["frame"], p["on_break"]) for p in extra] == [(1010, True)]


def test_a_video_starting_while_the_balls_are_racked_has_no_rack_before_the_break():
    # 3000 frames (longer than a short rack) of re-racking with nothing potted, then the break and one rack
    racked = [(RED, [(90 + k, 0, 3008, (300 + 22 * k, 250))]) for k in range(5)]
    spread = [(c, [(10 + k, 3010, 3100, (300 + 40 * k, 250))]) for k, c in enumerate([YELLOW] * 4 + [RED] * 4)]
    frames = recording(racked + spread + [(BLUE, [(1, 3010, 5000, (200, 100))]), (BLACK, [(3, 3010, 8990, (700, 300))]),
                                          (WHITE, [(4, 3010, 8990, (800, 200))])], range(0, 9002, 2))
    racks = A.analyze(frames)
    assert racks[0]["break"] == 3010


def test_a_ball_seen_again_right_where_it_was_left_is_the_same_ball_however_late_and_whatever_its_color():
    # blue stands still, hidden behind a player from 100 to 2500, and is seen again there in the player's shade:
    # too far in color to link by color, too late to be a ball hidden when the balls were taken
    shade = (60, 130, 110)
    frames = recording([(BLUE, [(1, 0, 100, (300, 300))]), (shade, [(9, 2500, 2700, (302, 301))])], range(0, 2702, 2))
    balls = A.chains(A.segments(frames, 0, 3000), at=10)
    assert len(balls) == 1 and [s["id"] for s in balls[0]] == [1, 9]


def test_with_no_ball_put_back_the_rack_ends_a_valley_window_after_the_valley_not_at_it():
    # the 9 potted 100 frames after the valley (hidden in its window) is still in the rack
    def seg(t0, t1, p):
        return {"cue": False, "t0": t0, "t1": t1, "p0": p, "p1": p}
    assert A.find_rack_end([[seg(2, 900, (300, 300))]], 2000, valley=800, at=2) == 800 + A.VALLEY_WINDOW
    assert A.find_rack_end([[seg(2, 900, (300, 300))]], 860, valley=800, at=2) == 859  # never past the next rack


def test_a_bright_yellow_ball_is_no_cue_ball():
    bright_yellow = (225, 120, 205)  # as light as the cue ball under a strong lamp, but yellow
    frames = recording([(WHITE, [(1, 0, 100, (200, 200))]), (bright_yellow, [(2, 0, 100, (600, 200))])],
                       range(0, 102, 2))
    cue = {s["id"]: s["cue"] for s in A.segments(frames, 0, 1000)}
    assert cue == {1: True, 2: False}


def test_balls_cleared_by_hand_after_an_early_win_are_no_pots():
    racked = [(RED, [(90 + k, 900, 1008, (300 + 22 * k, 250))]) for k in range(5)]
    spread = [(c, [(10 + k, 1010, 1100, (300 + 40 * k, 250))]) for k, c in enumerate([YELLOW] * 4 + [RED] * 4)]
    balls = racked + spread + [
        (BLACK, [(3, 1010, 2000, (700, 300))]),  # potted at 2000: the winning ball
        (BLUE, [(1, 1010, 3000, (200, 100))]),   # then the balls left are taken off the table within 2 s
        (GOLD, [(5, 1010, 3030, (100, 450))]),
        (GREEN, [(2, 1010, 3060, (500, 240))]),
        (WHITE, [(4, 1010, 8990, (800, 200))]),
    ]
    rack = A.analyze(recording(balls, range(900, 9002, 2)), fps=30)[0]
    assert [p["frame"] for p in rack["pots"] if p["frame"] > 1100] == [2000]
    assert rack["end"] <= 3000


def test_balls_potted_on_the_break_are_a_full_rack_less_the_balls_left_on_the_table():
    # 9-ball at 30 fps: once the balls stop, 7 balls (6 object balls and the cue ball) are seen, one of them boxed
    # twice, and now and then one hidden by a player: 3 went down on the break, one of them seen dropping
    left = [(100 + 80 * k, 250) for k in range(7)]
    frames = [{"f": f, "balls": [[x, y] for x, y in (left[:-1] if f % 10 == 0 else left)] + [[105, 252]]}
              for f in range(1000, 1700, 2)]
    pots = [{"frame": 1040, "pos": (0, 0), "color": None, "on_break": True},
            {"frame": 1650, "pos": (500, 0), "color": None, "on_break": False}]
    out = A._break_pots_by_count(frames, 1000, pots, rack_balls=9, fps=30)
    assert [(p["frame"], p["pos"] is None, p["on_break"]) for p in out] == [
        (1040, False, True), (1000, True, True), (1000, True, True), (1650, False, False)]
