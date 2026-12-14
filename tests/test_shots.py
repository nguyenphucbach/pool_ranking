"""offline.shots: shots from cue ball moves, innings, misses and fouls."""
from offline import shots as S


def cue_track(spec, stop):
    """spec: [(frame, (x, y) or None), ...] held until the next entry -> [(frame, pos)] every 2 frames."""
    out, k = [], 0
    for f in range(0, stop, 2):
        while k + 1 < len(spec) and spec[k + 1][0] <= f:
            k += 1
        out.append((f, spec[k][1]))
    return out


def test_a_shot_is_a_cue_ball_move_and_a_still_ball_jittering_is_none():
    cue = cue_track([(0, (100, 100)), (200, (102, 101)), (400, (160, 100)), (420, (300, 200)), (430, (310, 205))],
                    1000)
    shots = S.find_shots(cue)
    assert len(shots) == 1 and 380 <= shots[0]["t0"] <= 400 and shots[0]["p1"] == (310, 205)


def test_two_shots_apart_are_two():
    cue = cue_track([(0, (100, 100)), (100, (300, 100)), (500, (300, 300))], 900)
    assert len(S.find_shots(cue)) == 2


def frames_of(cue):
    return [{"f": f, "balls": [] if p is None else [[p[0], p[1], 0, 0, 10, 10, "cueball", 0.9, 250, 128, 128]]}
            for f, p in cue]


def test_balls_hit_after_the_last_pot_of_a_rack_that_ended_are_no_shots():
    cue = cue_track([(0, (100, 100)), (100, (300, 100)), (300, (300, 300)), (500, (500, 300))], 700)
    pots = [{"frame": 130, "on_break": False}]
    ended = S.rack_shots(frames_of(cue) + [{"f": 900, "balls": []}], {"start": 0, "break": 0, "end": 700,
                                                                          "pots": pots})
    cut = S.rack_shots(frames_of(cue), {"start": 0, "break": 0, "end": 700, "pots": pots})
    assert len(ended) == 1 and len(cut) == 3


def test_a_cue_ball_hidden_while_still_rolling_is_the_same_shot():
    cue = cue_track([(0, (100, 100))] + [(100 + 4 * k, (100 + 8 * k, 100)) for k in range(30)]
                    + [(220, None), (300, (600, 300))], 500)
    assert len(S.find_shots(cue)) == 1


def test_the_cue_ball_potted_is_a_foul_and_putting_it_back_by_hand_is_no_shot():
    cue = cue_track([(0, (500, 250)), (100, (700, 100)), (110, (980, 20)), (120, None), (400, (300, 300))], 600)
    found = S.find_shots(cue)
    assert len(found) == 2 and found[1]["hidden"]
    assert S._scratched(found[0], cue, 400)
    assert not S._scratched({**found[0], "p1": (600, 250)}, cue, 400)
    shots = S.rack_shots(frames_of(cue), {"start": 0, "break": 0, "end": 600, "pots": []})
    assert len(shots) == 1 and shots[0]["foul"]


def test_a_shot_hidden_by_the_player_in_front_of_the_cue_ball_is_a_shot():
    # the shooter stands between the camera and the cue ball: it is seen again only where it stopped
    cue = cue_track([(0, (500, 250)), (100, (700, 100)), (110, (720, 110)), (200, None), (500, (300, 300))], 700)
    shots = S.rack_shots(frames_of(cue), {"start": 0, "break": 0, "end": 700, "pots": []})
    assert len(shots) == 2 and not shots[0]["foul"] and shots[1]["t0"] < 200 < 500 <= shots[1]["t1"]


def shot(pots=0, foul=False, by=None):
    return {"pots": [{"frame": 0, "on_break": False, "by": by} for _ in range(pots)], "foul": foul}


def test_a_turn_goes_on_while_balls_drop_and_ends_on_a_miss_or_a_foul():
    inns = S.innings([shot(), shot(1, by="B"), shot(1), shot(), shot(foul=True), shot(1), shot(1)])
    assert [(len(i["shots"]), i["pots"], i["end"]) for i in inns] == [
        (1, 0, "miss"), (3, 2, "miss"), (1, 0, "foul"), (2, 2, "rack end")]
    assert [i["by"] for i in inns] == ["A", "B", "A", "B"]  # named from the one pot known, by turns


def test_player_stats_add_up_the_innings():
    st = S.player_stats([S.innings([shot(by="A"), shot(1, by="B"), shot(), shot(1, by="A")])])
    assert st["A"] == {"innings": 2, "shots": 2, "pots": 1, "misses": 1, "fouls": 0}
    assert st["B"] == {"innings": 1, "shots": 2, "pots": 1, "misses": 1, "fouls": 0}


def test_the_cue_ball_moving_again_right_after_it_stopped_is_the_same_shot():
    # it rolls, sits still a moment (SHOT_GAP), then rolls on: no time for a player to aim another shot
    cue = cue_track([(0, (100, 100)), (100, (200, 100)), (110, (300, 100)), (150, (300, 100)), (190, (380, 140)),
                     (200, (450, 180))], 600)
    shots = S.find_shots(cue)
    assert len(shots) == 1 and shots[0]["p1"] == (450, 180)


def test_the_cue_ball_seen_elsewhere_for_a_moment_and_back_on_its_spot_is_no_shot():
    # a white glove taken for the cue ball once, the cue ball hidden, then seen on its spot again
    glove = cue_track([(0, (250, 270)), (200, (30, 200)), (202, None), (300, (250, 271))], 600)
    # seen elsewhere after a long absence, then back on its spot right away
    hop = cue_track([(0, (250, 270)), (100, None), (200, (900, 320)), (204, (900, 320)), (208, None),
                     (300, (252, 271))], 600)
    assert S.find_shots(glove) == [] and S.find_shots(hop) == []


def test_a_cue_ball_drawn_back_to_its_spot_is_still_a_shot():
    cue = cue_track([(0, (300, 200)), (100, (360, 200)), (104, (420, 200)), (108, (480, 200)), (112, (420, 200)),
                     (116, (360, 200)), (120, (302, 201))], 400)
    assert len(S.find_shots(cue)) == 1


def test_a_cue_ball_hidden_near_a_pocket_and_seen_again_right_there_is_no_foul():
    # it stops by a corner pocket and the next player stands in front of it for a while
    cue = cue_track([(0, (500, 250)), (100, (700, 350)), (110, (950, 470)), (120, None), (800, (948, 466))], 1000)
    shot = S.find_shots(cue)[0]
    assert not S._scratched(shot, cue, 1000)


def test_a_slow_roll_after_a_fast_one_is_the_same_shot():
    # fast, then rolling on too slowly to count as a move, then on again: never at rest, so one shot
    fast = [(100 + 2 * k, (100 + 30 * k, 100)) for k in range(10)]
    slow = [(120 + 2 * k, (370 + k, 100)) for k in range(40)]
    cue = cue_track([(0, (100, 100))] + fast + slow + [(200, (450, 100)), (210, (470, 100))], 400)
    assert len(S.find_shots(cue)) == 1


def test_a_ball_at_rest_between_two_moves_makes_two_shots():
    cue = cue_track([(0, (100, 100)), (100, (300, 100)), (104, (305, 100)), (300, (400, 100))], 500)
    assert len(S.find_shots(cue)) == 2
