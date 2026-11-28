"""offline.crawl: queued videos through run.py."""
import datetime

from offline import crawl, store


def test_the_game_is_read_from_the_title():
    assert crawl.game_of("NGUYỄN HOÀNG (G) - KHOA NGUYỄN (H), 𝐆𝐈𝐀̉𝐈 𝐏𝐎𝐎𝐥 𝟗 𝐁𝐈") == "9ball"
    assert crawl.game_of("[S6] BẢNG D | A VS B | LEC BILLIARDS POOL |  9 - BALL OPEN F-G-H-I 2026") == "9ball"
    assert crawl.game_of("Giải pool 10 bi phân hạng") == "10ball"
    assert crawl.game_of("Chung kết 10-ball") == "10ball"
    assert crawl.game_of("Giải bida lỗ phân hạng") is None


def test_run_py_gets_the_url_the_database_and_the_game_when_known():
    cmd = crawl.command({"url": "https://youtu.be/x", "title": "A vs B pool 9 bi"}, "data/stats.db")
    assert cmd[2:] == ["--url", "https://youtu.be/x", "--db", "data/stats.db", "--game", "9ball"]
    assert "--game" not in crawl.command({"url": "u", "title": "bida lỗ"}, "d.db")
    assert crawl.command({"url": "u", "title": "t"}, "d.db", "firefox")[-2:] == ["--cookies-from-browser", "firefox"]


def test_only_candidates_are_queued_and_marking_takes_them_off():
    db = store.connect(":memory:")
    for i, status in [("a", "candidate"), ("b", "rejected"), ("c", "candidate")]:
        store.save_video(db, {"id": i, "url": f"u/{i}", "title": i, "status": status})
    assert [v["id"] for v in store.videos_to_analyze(db)] == ["a", "c"]
    assert [v["id"] for v in store.videos_to_analyze(db, limit=1)] == ["a"]
    store.mark_video(db, "a", "failed", "no table")
    assert [v["id"] for v in store.videos_to_analyze(db)] == ["c"]
    assert db.execute("SELECT status, reason FROM videos WHERE id = 'a'").fetchone() == ("failed", "no table")


def test_the_last_line_that_says_something():
    assert crawl.last_line("a\nTraceback\nValueError: bad\n\n") == "ValueError: bad"
    assert crawl.last_line("") == ""


def test_the_stop_time_is_the_next_time_the_clock_shows_it():
    night = datetime.datetime(2026, 11, 28, 23, 0)
    assert crawl.deadline("07:00", night) == datetime.datetime(2026, 11, 29, 7, 0)
    early = datetime.datetime(2026, 11, 29, 1, 30)
    assert crawl.deadline("07:00", early) == datetime.datetime(2026, 11, 29, 7, 0)


def test_three_failures_in_a_row_put_those_videos_back_in_the_queue_and_stop(tmp_path, monkeypatch):
    import subprocess
    import sys
    path = str(tmp_path / "s.db")
    db = store.connect(path)
    for i in "abcde":
        store.save_video(db, {"id": i, "url": f"u/{i}", "title": i, "status": "candidate"})
    db.close()
    runs = []

    def fake_run(cmd, **kw):
        runs.append(cmd)
        ok = "-c" in cmd or cmd[3] == "u/a"  # the library check passes; only video a analyzes
        return subprocess.CompletedProcess(cmd, 0 if ok else 1, "saved" if ok else "", "" if ok else "OSError: no GPU")

    monkeypatch.setattr(crawl.subprocess, "run", fake_run)
    monkeypatch.setattr(crawl, "LOGS", str(tmp_path / "logs"))
    monkeypatch.setattr(sys, "argv", ["crawl.py", "--db", path])
    crawl.main()
    db = store.connect(path)
    got = dict(db.execute("SELECT id, status FROM videos"))
    assert got == {"a": "analyzed", "b": "candidate", "c": "candidate", "d": "candidate", "e": "candidate"}
    assert len(runs) == 1 + 4  # the check, a, then b c d failing: e is not tried
