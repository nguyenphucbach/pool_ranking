"""offline.run: a whole video's racks that cannot be right are not saved."""
from offline import run


def rack(pots):
    return {"pots": [{}] * pots}


def test_a_normal_match_is_kept():
    assert run.doubtful([rack(9), rack(7), rack(8)], minutes=20) is None


def test_few_pots_per_rack_or_few_racks_for_the_length_are_doubtful():
    assert run.doubtful([], 60) == "no rack found"
    assert "pots per rack" in run.doubtful([rack(5), rack(3), rack(4)], minutes=15)  # another camera most of the time
    assert "racks in 116 minutes" in run.doubtful([rack(9)], minutes=116)  # a wrong outline: one rack all match
