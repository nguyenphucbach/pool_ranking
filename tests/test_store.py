"""offline.store: matches, racks and pots in SQLite."""
from offline import store

RACKS = [
    {"start": 1, "break": None, "end": 600, "pots": [{"frame": 120, "color": (120.0, 170.0, 160.0)}]},
    {"start": 700, "break": 700, "end": 1800, "pots": [{"frame": 900, "color": None, "on_break": True},
                                                        {"frame": 1500, "color": None}]},
]
MATCH = {"source": "https://example.com/v", "video": "data/raw/v.mp4", "title": "Final",
         "players": ("A", "B"), "clip_start": 600.0, "fps": 60.0}


def test_a_match_is_saved_with_its_racks_and_pots_timed_in_the_source():
    db = store.connect(":memory:")
    mid = store.save_match(db, MATCH, RACKS)
    assert db.execute("SELECT player_a, player_b, title FROM matches WHERE id = ?", (mid,)).fetchone() == ("A", "B", "Final")
    assert db.execute("SELECT rack, break_frame, end_frame FROM racks ORDER BY rack").fetchall() == [(1, None, 600), (2, 700, 1800)]
    assert db.execute("SELECT rack, frame, seconds, on_break FROM pots ORDER BY frame").fetchall() == [
        (1, 120, 602.0, 0), (2, 900, 615.0, 1), (2, 1500, 625.0, 0)]


def test_analyzing_the_same_clip_again_replaces_it():
    db = store.connect(":memory:")
    store.save_match(db, MATCH, RACKS)
    store.save_match(db, MATCH, RACKS[:1])
    assert db.execute("SELECT COUNT(*) FROM matches").fetchone() == (1,)
    assert db.execute("SELECT COUNT(*) FROM racks").fetchone() == (1,)
    assert db.execute("SELECT COUNT(*) FROM pots").fetchone() == (1,)


def test_shots_are_saved_by_inning_with_the_layout_after_them():
    shot = {"t0": 960, "pots": [{"frame": 1000}], "foul": False, "after": [[500, 250, 250, 128, 128, True]]}
    miss = {"t0": 1200, "pots": [], "foul": False, "after": []}
    racks = [RACKS[0], {**RACKS[1], "innings": [{"by": "B", "shots": [shot, miss]}, {"by": "A", "shots": [miss]}]}]
    db = store.connect(":memory:")
    store.save_match(db, MATCH, racks)
    assert db.execute("SELECT rack, shot, inning, frame, seconds, by, pots, foul FROM shots ORDER BY shot").fetchall() == [
        (2, 1, 1, 960, 616.0, "B", 1, 0), (2, 2, 1, 1200, 620.0, "B", 0, 0), (2, 3, 2, 1200, 620.0, "A", 0, 0)]
    assert db.execute("SELECT layout FROM shots WHERE shot = 1").fetchone() == ("[[500, 250, 250, 128, 128, true]]",)


def test_times_are_read_as_seconds_minutes_or_hours():
    from offline.run import parse_time
    assert [parse_time(t) for t in ("90", "1:30", "1:01:30", "10:00")] == [90, 90, 3690, 600]


def test_ranks_are_saved_with_the_players():
    db = store.connect(":memory:")
    mid = store.save_match(db, dict(MATCH, ranks=("G", "H+")), RACKS)
    assert db.execute("SELECT rank_a, rank_b FROM matches WHERE id = ?", (mid,)).fetchone() == ("G", "H+")


def test_a_database_from_before_ranks_gets_the_columns(tmp_path):
    import sqlite3
    path = str(tmp_path / "old.db")
    old = sqlite3.connect(path)
    old.execute("CREATE TABLE matches (id INTEGER PRIMARY KEY, source TEXT NOT NULL, video TEXT NOT NULL, title TEXT, "
                "player_a TEXT, player_b TEXT, clip_start REAL NOT NULL, fps REAL NOT NULL, analyzed_at TEXT NOT NULL)")
    old.commit()
    old.close()
    db = store.connect(path)
    store.save_match(db, MATCH, RACKS)
    assert db.execute("SELECT rank_a, rank_b FROM matches").fetchone() == (None, None)


def test_racks_the_board_says_were_missed_are_saved_with_the_match():
    db = store.connect(":memory:")
    mid = store.save_match(db, dict(MATCH, racks_missed=1), RACKS)
    assert db.execute("SELECT racks_missed FROM matches WHERE id = ?", (mid,)).fetchone() == (1,)
    mid = store.save_match(db, dict(MATCH, clip_start=0.0), RACKS)
    assert db.execute("SELECT racks_missed FROM matches WHERE id = ?", (mid,)).fetchone() == (None,)


def test_the_level_of_a_match_is_saved():
    db = store.connect(":memory:")
    mid = store.save_match(db, dict(MATCH, level="E,F"), RACKS)
    assert db.execute("SELECT level FROM matches WHERE id = ?", (mid,)).fetchone() == ("E,F",)


def test_a_channel_s_success_is_its_share_of_videos_that_gave_a_match():
    db = store.connect(":memory:")
    for i, status in enumerate(["analyzed", "analyzed", "failed", "candidate"]):
        store.save_video(db, {"id": str(i), "url": "u", "channel": "club", "status": status})
    assert store.channel_success(db) == {"club": (2 + 1) / (3 + 2)}


def test_dropping_a_source_deletes_its_matches_racks_and_pots():
    db = store.connect(":memory:")
    store.save_match(db, MATCH, RACKS)
    store.save_match(db, dict(MATCH, source="https://example.com/other"), RACKS)
    assert store.drop_matches(db, MATCH["source"]) == 1
    assert db.execute("SELECT COUNT(*) FROM matches").fetchone() == (1,)
    assert db.execute("SELECT COUNT(*) FROM racks").fetchone() == (2,)
    assert db.execute("SELECT COUNT(*) FROM pots").fetchone() == (3,)
