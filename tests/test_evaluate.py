"""offline.evaluate: one pot F1 over clips."""
from offline import evaluate


def test_f1_of_pots():
    assert evaluate.f1(8, 10, 8) == 2 * 8 / 18
    assert evaluate.f1(0, 0, 0) == 1.0
    assert evaluate.f1(0, 5, 0) == 0.0


def test_micro_pools_the_pots_and_macro_weighs_each_clip_the_same():
    clips = [{"truth": 10, "predicted": 10, "found": 10, "exact": 2, "racks": 2, "breaks_right": 1, "breaks": 2},
             {"truth": 2, "predicted": 2, "found": 0, "exact": 0, "racks": 1, "breaks_right": 0, "breaks": 1}]
    s = evaluate.summary(clips)
    assert s["micro_f1"] == 2 * 10 / 24
    assert s["macro_f1"] == 0.5
    assert s["recall"] == 10 / 12 and s["precision"] == 10 / 12
    assert s["exact_racks"] == 2 / 3 and s["break_right"] == 1 / 3
