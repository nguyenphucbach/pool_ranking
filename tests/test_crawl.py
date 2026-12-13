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

    def fake_run(cmd, **kw):  # the library check passes
        runs.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    class FakePopen:
        def __init__(self, cmd, stdout, stderr, **kw):
            runs.append(cmd)
            ok = cmd[3] == "u/a"  # only video a analyzes
            (stdout if ok else stderr).write("saved" if ok else "OSError: no GPU")
            self.returncode = 0 if ok else 1

        def poll(self):
            return self.returncode

    monkeypatch.setattr(crawl.subprocess, "run", fake_run)
    monkeypatch.setattr(crawl.subprocess, "Popen", FakePopen)
    monkeypatch.setattr(crawl, "POLL", 0)
    monkeypatch.setattr(crawl, "LOGS", str(tmp_path / "logs"))
    monkeypatch.setattr(crawl, "LOCK", str(tmp_path / "crawl.pid"))
    monkeypatch.setattr(sys, "argv", ["crawl.py", "--db", path, "--jobs", "1"])
    crawl.main()
    db = store.connect(path)
    got = dict(db.execute("SELECT id, status FROM videos"))
    assert got == {"a": "analyzed", "b": "candidate", "c": "candidate", "d": "candidate", "e": "candidate"}
    assert len(runs) == 1 + 4  # the check, a, then b c d failing: e is not tried


def test_videos_with_no_table_do_not_stop_the_crawl(tmp_path, monkeypatch):
    import subprocess
    import sys
    path = str(tmp_path / "s.db")
    db = store.connect(path)
    for i in "abcd":
        store.save_video(db, {"id": i, "url": f"u/{i}", "title": i, "status": "candidate"})
    db.close()

    class FakePopen:
        def __init__(self, cmd, stdout, stderr, **kw):
            stderr.write("table not found: the outline in x.jpg is no table")  # what SystemExit(msg) prints
            self.returncode = 1

        def poll(self):
            return self.returncode

    monkeypatch.setattr(crawl.subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, "", ""))
    monkeypatch.setattr(crawl.subprocess, "Popen", FakePopen)
    monkeypatch.setattr(crawl, "POLL", 0)
    monkeypatch.setattr(crawl, "LOGS", str(tmp_path / "logs"))
    monkeypatch.setattr(crawl, "LOCK", str(tmp_path / "crawl.pid"))
    monkeypatch.setattr(sys, "argv", ["crawl.py", "--db", path, "--jobs", "1"])
    crawl.main()
    db = store.connect(path)
    assert set(dict(db.execute("SELECT id, status FROM videos")).values()) == {"failed"}  # all 4 tried


def test_a_channel_whose_videos_are_no_pool_match_three_times_in_a_row_is_skipped(tmp_path, monkeypatch):
    import subprocess
    import sys
    path = str(tmp_path / "s.db")
    db = store.connect(path)
    for i in "abcdef":
        store.save_video(db, {"id": i, "url": f"u/{i}", "title": i, "status": "candidate",
                              "channel": "carom club" if i < "f" else "pool club"})
    db.close()

    class FakePopen:  # the carom club's videos have no pool match; the pool club's has
        def __init__(self, cmd, stdout, stderr, **kw):
            ok = cmd[3] == "u/f"
            (stdout if ok else stderr).write("saved" if ok else "not saved: 0.0 pots per rack")
            self.returncode = 0 if ok else 1

        def poll(self):
            return self.returncode

    monkeypatch.setattr(crawl.subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, "", ""))
    monkeypatch.setattr(crawl.subprocess, "Popen", FakePopen)
    monkeypatch.setattr(crawl, "POLL", 0)
    monkeypatch.setattr(crawl, "LOGS", str(tmp_path / "logs"))
    monkeypatch.setattr(crawl, "LOCK", str(tmp_path / "crawl.pid"))
    monkeypatch.setattr(sys, "argv", ["crawl.py", "--db", path, "--jobs", "1"])
    crawl.main()
    db = store.connect(path)
    assert dict(db.execute("SELECT id, status FROM videos")) == {
        "a": "failed", "b": "failed", "c": "failed", "d": "candidate", "e": "candidate", "f": "analyzed"}


def test_internet_drops_queue_the_videos_again_without_stopping_the_crawl(tmp_path, monkeypatch):
    import subprocess
    import sys
    path = str(tmp_path / "s.db")
    db = store.connect(path)
    for i in "abcde":
        store.save_video(db, {"id": i, "url": f"u/{i}", "title": i, "status": "candidate"})
    db.close()
    runs = []

    class FakePopen:  # the internet is down for b's first try and for every try of c
        def __init__(self, cmd, stdout, stderr, **kw):
            runs.append(cmd[3])
            down = cmd[3] == "u/c" or (cmd[3] == "u/b" and runs.count("u/b") == 1)
            (stderr if down else stdout).write("Failed to resolve 'www.youtube.com'" if down else "saved")
            self.returncode = 1 if down else 0

        def poll(self):
            return self.returncode

    monkeypatch.setattr(crawl.subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, "", ""))
    monkeypatch.setattr(crawl.subprocess, "Popen", FakePopen)
    monkeypatch.setattr(crawl, "online", lambda: True)
    monkeypatch.setattr(crawl, "POLL", 0)
    monkeypatch.setattr(crawl, "LOGS", str(tmp_path / "logs"))
    monkeypatch.setattr(crawl, "LOCK", str(tmp_path / "crawl.pid"))
    monkeypatch.setattr(sys, "argv", ["crawl.py", "--db", path, "--jobs", "1"])
    crawl.main()
    db = store.connect(path)
    assert dict(db.execute("SELECT id, status FROM videos")) == {
        "a": "analyzed", "b": "analyzed", "c": "candidate", "d": "analyzed", "e": "analyzed"}
    assert runs.count("u/c") == 3  # tried 3 times, then left for the next run


def test_videos_still_running_when_the_machine_fails_are_queued_again(tmp_path, monkeypatch):
    import subprocess
    import sys
    path = str(tmp_path / "s.db")
    db = store.connect(path)
    for i in "abcde":
        store.save_video(db, {"id": i, "url": f"u/{i}", "title": i, "status": "candidate"})
    db.close()

    class FakePopen:  # every video fails
        def __init__(self, cmd, stdout, stderr, **kw):
            stderr.write("OSError: no GPU")

        def poll(self):
            self.returncode = 1
            return 1

    monkeypatch.setattr(crawl.subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, "", ""))
    monkeypatch.setattr(crawl.subprocess, "Popen", FakePopen)
    monkeypatch.setattr(crawl, "POLL", 0)
    monkeypatch.setattr(crawl, "LOGS", str(tmp_path / "logs"))
    monkeypatch.setattr(crawl, "LOCK", str(tmp_path / "crawl.pid"))
    monkeypatch.setattr(sys, "argv", ["crawl.py", "--db", path, "--jobs", "4"])
    crawl.main()
    db = store.connect(path)
    assert set(dict(db.execute("SELECT id, status FROM videos")).values()) == {"candidate"}


def test_videos_whose_title_gives_ranks_go_first_each_part_in_its_order():
    queue = [{"id": i, "title": t} for i, t in [("a", "Pool 9 bi | X vs Y"), ("b", "X (G) - Y (H) | Pool"),
                                                 ("c", "Pool 9 bi | Z vs W"), ("d", "Giải hạng E | Z vs W")]]
    assert [v["id"] for v in crawl.ranked_first(queue)] == ["b", "d", "a", "c"]


def test_professionals_go_last():
    queue = [{"id": i, "title": t} for i, t in [("a", "Minh Tài - Vũ Quang Huy | Vòng 2 Giải VĐQG 2021 | 9 Ball"),
                                                 ("b", "X vs Y | 2026 WPA Men's 10-Ball World Championship"),
                                                 ("c", "Pool 9 bi | Z vs W"), ("d", "Giải hạng E | Z vs W")]]
    assert [v["id"] for v in crawl.ranked_first(queue)] == ["d", "c", "a", "b"]


def test_a_crawl_whose_process_has_ended_does_not_hold_the_next_one(tmp_path, monkeypatch):
    import os
    import subprocess
    import sys
    lock = tmp_path / "crawl.pid"
    ended = subprocess.Popen([sys.executable, "-c", "pass"])
    ended.wait()
    lock.write_text(str(ended.pid))
    monkeypatch.setattr(crawl, "LOCK", str(lock))
    crawl.wait_turn()
    assert lock.read_text() == str(os.getpid())


def test_channels_whose_videos_give_a_match_most_often_go_first_within_a_part():
    queue = [{"id": i, "title": "Pool 9 bi | X vs Y", "channel": c} for i, c in [("a", "arena"), ("b", "new"), ("c", "club")]]
    assert [v["id"] for v in crawl.ranked_first(queue, {"arena": 0.38, "club": 0.89})] == ["c", "b", "a"]
