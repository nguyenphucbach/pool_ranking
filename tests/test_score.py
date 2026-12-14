"""offline.score: turning a recording into predictions, and scoring them against ground truth."""
from offline.score import online_predictions, score

TRUTH = {"total_balls": 11, "racks": [
    {"break": None, "end": 900, "pots": [{"ball": "purple", "seen": 190, "gone": 350}], "left": ["navy", "white"]},
    {"break": [1950, 2100], "end": 6000, "pots": [
        {"ball": "yellow", "seen": 2700, "gone": 2850},
        {"ball": "blue", "seen": 3060, "gone": 3180},
    ], "left": ["white"]},
]}


def frame(f, potted, events=()):
    return {"f": f, "potted": potted, "events": list(events)}


def test_online_predictions_reads_pots_racks_and_take_backs():
    frames = [frame(100, 0), frame(250, 1), frame(400, 3), frame(500, 2),  # +1, +2, then one taken back
              frame(1900, 0, ["[NEW RACK] detected at frame 950"]), frame(2800, 1)]
    p = online_predictions(frames)
    assert p["rack_starts"] == [1900] and p["pots"] == [250, 400, 2800]
    assert p["potted"][-1] == (2800, 1)


def test_potted_count_shown_at_rack_end():
    series = [(100, 7), (880, 9), (2000, 0), (5990, 10), (6100, 2)]  # re-racking after 6000 is not read
    s = score(TRUTH, {"rack_starts": [], "pots": [], "potted": series})
    assert [(x["final_truth"], x["final"]) for x in s["racks"]] == [(9, 9), (10, 10)]
    assert s["final_right"] == 1.0


def test_perfect_prediction_scores_full_marks():
    s = score(TRUTH, {"rack_starts": [1900], "pots": [300, 2800, 3100]})
    assert s["exact_racks"] == 1.0 and s["pot_recall"] == 1.0 and s["pot_precision"] == 1.0
    assert s["rack_split"] == {"truth": 1, "found": 1, "extra": 0}


def test_missed_false_and_late_pots():
    # rack 1: nothing predicted; rack 2: one pot far too late (false + missed) and one right
    s = score(TRUTH, {"rack_starts": [], "pots": [2800, 5000]})
    assert [(x["found"], x["missed"], x["false"], x["exact"]) for x in s["racks"]] == [(0, 1, 0, False), (1, 1, 1, True)]
    assert s["pot_recall"] == 1 / 3 and s["pot_precision"] == 1 / 2
    assert s["rack_split"]["found"] == 0


def test_a_rack_start_long_before_the_break_is_extra():
    s = score(TRUTH, {"rack_starts": [500, 1700], "pots": []})
    assert s["rack_split"] == {"truth": 1, "found": 1, "extra": 1}
