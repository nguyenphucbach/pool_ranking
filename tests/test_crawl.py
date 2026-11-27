"""offline.crawl: queued videos through run.py."""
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
