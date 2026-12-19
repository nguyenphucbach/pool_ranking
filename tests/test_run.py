"""offline.run: a whole video's racks that cannot be right are not saved."""
import json

import pytest

from offline import run


def rack(pots):
    return {"pots": [{}] * pots}


def test_a_normal_match_is_kept():
    assert run.doubtful([rack(9), rack(7), rack(8)], minutes=20) is None


def test_few_pots_per_rack_or_few_racks_for_the_length_are_doubtful():
    assert run.doubtful([], 60) == "no rack found"
    assert "pots per rack" in run.doubtful([rack(5), rack(3), rack(4)], minutes=15)  # another camera most of the time
    assert "racks in 116 minutes" in run.doubtful([rack(9)], minutes=116)  # a wrong outline: one rack all match


def _early(tmp_path, monkeypatch, minutes, racks):
    rec = tmp_path / "v.jsonl"
    rec.write_text(json.dumps({"fps": 30.0, "frame_count": int(minutes * 60 * 30), "corners": []}) + "\n")
    monkeypatch.setattr(run, "analyze", lambda frames, game, fps: racks)
    run.give_up_early(str(rec))


def test_give_up_early_stops_a_long_video_without_pots(tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="^not saved: 1 racks, 1 pots in the first 30 minutes"):
        _early(tmp_path, monkeypatch, 120, [{"pots": [1]}])
    with pytest.raises(SystemExit, match="^not saved: 0 racks"):
        _early(tmp_path, monkeypatch, 120, [])


def test_give_up_early_keeps_short_videos_and_real_racks(tmp_path, monkeypatch):
    _early(tmp_path, monkeypatch, 40, [])  # under 45 minutes: judged on the whole video instead
    _early(tmp_path, monkeypatch, 120, [{"pots": list(range(8))}, {"pots": list(range(5))}])
