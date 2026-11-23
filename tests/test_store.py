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


def test_times_are_read_as_seconds_minutes_or_hours():
    from offline.run import parse_time
    assert [parse_time(t) for t in ("90", "1:30", "1:01:30", "10:00")] == [90, 90, 3690, 600]
