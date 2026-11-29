from offline import replay


def ball(x, y, label="ball", lab=(128, 128, 128)):
    return [x, y, 0, 0, 10, 10, label, 0.9, *lab]


def test_each_frame_is_its_balls_in_table_px_with_the_cue_ball_marked():
    frames = [{"f": 2, "balls": [ball(10.4, 20.6), ball(500, 250, "cueball", (250, 128, 128)),
                                 ball(30, 40, lab=(None, None, None))]}]
    assert replay.frame_rows(frames) == [[2, 10, 21, 0x777777, 500, 250, -1, 30, 40, replay.GREY]]


def test_keeping_some_racks_keeps_their_frames_shots_and_pots():
    match = {"racks": [{"rack": k, "start": 100 * k, "break": 100 * k, "end": 100 * k + 90} for k in (1, 2, 3)],
             "shots": [{"rack": k, "frame": 100 * k + 5} for k in (1, 2, 3)],
             "pots": [{"rack": k, "frame": 100 * k + 9} for k in (1, 2, 3)]}
    frames = [{"f": f, "balls": []} for f in range(0, 400, 10)]
    kept, kept_frames = replay.keep_racks(match, frames, 2, 3)
    assert [r["rack"] for r in kept["racks"]] == [2, 3]
    assert [s["rack"] for s in kept["shots"]] == [2, 3] and [p["rack"] for p in kept["pots"]] == [2, 3]
    assert kept_frames[0]["f"] == 200 and kept_frames[-1]["f"] == 390
