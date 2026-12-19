"""Save analyzed matches to a SQLite database (default data/stats.db).

Tables:
    matches: id, source (URL or file), video (file analyzed), title, player_a, player_b, rank_a, rank_b (from the
             title, NULL if not known), clip_start (s into the source), fps, analyzed_at,
             racks_missed (score changes on the board that no rack found accounts for: racks the analysis
             missed; NULL when no board was read), level (the ranks the title gives the whole match or
             tournament, e.g. 'E,F', or 'QG' for a national championship; NULL if none), handicap (the balls
             that win a rack for the weaker player, e.g. '7' or '5,7,9,10'; NULL if none), handicap_by ('A'/'B':
             the stronger player, who gives it; NULL if not known)
    racks:  match_id, rack (1-based), start_frame, break_frame (NULL if the video starts mid-rack), end_frame,
             winner ('A' = player_a, 'B' = player_b, NULL if not known)
    pots:    match_id, rack, frame (in the analyzed video), seconds (into the source), color (L, a, b),
             on_break (1: dropped from the break shot, the break's result), by ('A'/'B': who potted it, NULL if not known)
    shots:   match_id, rack, shot (1-based in the rack, the break first), inning (1-based in the rack), frame,
             seconds, by ('A'/'B', NULL if not known), pots (balls it potted), foul (1: cue ball potted),
             layout (JSON [[x, y, L, a, b, is cue ball], ...]: the balls once they stopped, table px 1000 x 500).
             An inning ends with its last shot: a foul, a miss (no pot; safeties count as misses for now) or the
             rack's end.
    videos:  id (YouTube id), url, title, channel, duration (s), query (the search that found it), found_at,
             stillness (share of the picture unchanged between sampled frames), balls (most seen in one frame),
             status ('candidate' or 'rejected', from discover.py; then 'analyzed' or 'failed', from crawl.py),
             reason (why rejected or failed), ranks (the players'
             ranks written in the title, in order, e.g. 'G,H'; NULL if none)

Analyzing the same source and clip again replaces its rows.
"""
import datetime
import json
import sqlite3

SCHEMA = """
CREATE TABLE IF NOT EXISTS matches (
    id INTEGER PRIMARY KEY, source TEXT NOT NULL, video TEXT NOT NULL, title TEXT,
    player_a TEXT, player_b TEXT, clip_start REAL NOT NULL, fps REAL NOT NULL, analyzed_at TEXT NOT NULL,
    rank_a TEXT, rank_b TEXT, racks_missed INTEGER, level TEXT, handicap TEXT, handicap_by TEXT);
CREATE TABLE IF NOT EXISTS racks (
    match_id INTEGER NOT NULL REFERENCES matches(id) ON DELETE CASCADE, rack INTEGER NOT NULL,
    start_frame INTEGER NOT NULL, break_frame INTEGER, end_frame INTEGER NOT NULL, winner TEXT,
    PRIMARY KEY (match_id, rack));
CREATE TABLE IF NOT EXISTS pots (
    match_id INTEGER NOT NULL REFERENCES matches(id) ON DELETE CASCADE, rack INTEGER NOT NULL,
    frame INTEGER NOT NULL, seconds REAL NOT NULL, color_l REAL, color_a REAL, color_b REAL,
    on_break INTEGER NOT NULL DEFAULT 0, by TEXT);
CREATE TABLE IF NOT EXISTS shots (
    match_id INTEGER NOT NULL REFERENCES matches(id) ON DELETE CASCADE, rack INTEGER NOT NULL,
    shot INTEGER NOT NULL, inning INTEGER NOT NULL, frame INTEGER NOT NULL, seconds REAL NOT NULL, by TEXT,
    pots INTEGER NOT NULL, foul INTEGER NOT NULL, layout TEXT, PRIMARY KEY (match_id, rack, shot));
CREATE TABLE IF NOT EXISTS videos (
    id TEXT PRIMARY KEY, url TEXT NOT NULL, title TEXT, channel TEXT, duration REAL, query TEXT,
    found_at TEXT NOT NULL, stillness REAL, balls INTEGER, status TEXT NOT NULL, reason TEXT, ranks TEXT);
"""


def connect(path: str) -> sqlite3.Connection:
    db = sqlite3.connect(path, timeout=60)  # several videos analyzed at once save to it
    db.execute("PRAGMA foreign_keys = ON")
    db.executescript(SCHEMA)
    if "on_break" not in [c[1] for c in db.execute("PRAGMA table_info(pots)")]:  # a database from before on_break
        db.execute("ALTER TABLE pots ADD COLUMN on_break INTEGER NOT NULL DEFAULT 0")
    if "winner" not in [c[1] for c in db.execute("PRAGMA table_info(racks)")]:  # a database from before winners
        db.execute("ALTER TABLE racks ADD COLUMN winner TEXT")
    if "by" not in [c[1] for c in db.execute("PRAGMA table_info(pots)")]:  # a database from before `by`
        db.execute("ALTER TABLE pots ADD COLUMN by TEXT")
    if "rank_a" not in [c[1] for c in db.execute("PRAGMA table_info(matches)")]:  # a database from before ranks
        db.execute("ALTER TABLE matches ADD COLUMN rank_a TEXT")
        db.execute("ALTER TABLE matches ADD COLUMN rank_b TEXT")
    if "racks_missed" not in [c[1] for c in db.execute("PRAGMA table_info(matches)")]:  # from before the check
        db.execute("ALTER TABLE matches ADD COLUMN racks_missed INTEGER")
    if "level" not in [c[1] for c in db.execute("PRAGMA table_info(matches)")]:  # from before levels
        db.execute("ALTER TABLE matches ADD COLUMN level TEXT")
    if "handicap" not in [c[1] for c in db.execute("PRAGMA table_info(matches)")]:  # from before handicaps
        db.execute("ALTER TABLE matches ADD COLUMN handicap TEXT")
        db.execute("ALTER TABLE matches ADD COLUMN handicap_by TEXT")
    return db


def save_match(db: sqlite3.Connection, match: dict, racks: list) -> int:
    """match: {"source", "video", "title", "players": (a, b), "ranks": (a, b), "clip_start", "fps",
    "racks_missed", "level", "handicap", "handicap_by"}; racks: analyze() output, each
    with "innings" from shots.innings() when known. Returns the match id."""
    with db:
        db.execute("DELETE FROM matches WHERE source = ? AND clip_start = ? AND video = ?",
                   (match["source"], match["clip_start"], match["video"]))
        a, b = (list(match.get("players") or []) + [None, None])[:2]
        ra, rb = (list(match.get("ranks") or []) + [None, None])[:2]
        cur = db.execute(
            "INSERT INTO matches (source, video, title, player_a, player_b, rank_a, rank_b, clip_start, fps, "
            "analyzed_at, racks_missed, level, handicap, handicap_by) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (match["source"], match["video"], match.get("title"), a, b, ra, rb, match["clip_start"], match["fps"],
             datetime.datetime.now().isoformat(timespec="seconds"), match.get("racks_missed"), match.get("level"),
             match.get("handicap"), match.get("handicap_by")))
        mid = cur.lastrowid
        for k, r in enumerate(racks, 1):
            db.execute("INSERT INTO racks VALUES (?, ?, ?, ?, ?, ?)",
                       (mid, k, r["start"], r["break"], r["end"], r.get("winner")))
            for p in r["pots"]:
                lab = [float(v) for v in p["color"]] if p.get("color") is not None else [None] * 3
                db.execute("INSERT INTO pots VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                           (mid, k, p["frame"], match["clip_start"] + p["frame"] / match["fps"], *lab,
                            int(bool(p.get("on_break"))), p.get("by")))
            n = 0
            for i, inn in enumerate(r.get("innings", []), 1):
                for s in inn["shots"]:
                    n += 1
                    db.execute("INSERT INTO shots VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                               (mid, k, n, i, s["t0"], match["clip_start"] + s["t0"] / match["fps"], inn["by"],
                                len(s["pots"]), int(s["foul"]), json.dumps(s["after"])))
    return mid


def known_videos(db: sqlite3.Connection) -> set:
    """Ids of the videos discover.py already checked."""
    return {r[0] for r in db.execute("SELECT id FROM videos")}


def videos_to_analyze(db: sqlite3.Connection, limit: int | None = None) -> list:
    """The candidate videos, oldest found first: [{"id", "url", "title", "channel"}]."""
    rows = db.execute("SELECT id, url, title, channel FROM videos WHERE status = 'candidate' ORDER BY found_at, id"
                      + (" LIMIT ?" if limit else ""), (limit,) if limit else ()).fetchall()
    return [{"id": i, "url": u, "title": t, "channel": c} for i, u, t, c in rows]


def channel_success(db: sqlite3.Connection) -> dict:
    """channel -> share of its videos analyzed so far that gave a match: (analyzed + 1) / (analyzed + failed + 2),
    so a channel with little history sits near a half."""
    rows = db.execute("SELECT channel, SUM(status = 'analyzed'), SUM(status = 'failed') FROM videos "
                      "WHERE status IN ('analyzed', 'failed') GROUP BY channel").fetchall()
    return {c: (a + 1) / (a + f + 2) for c, a, f in rows}


def mark_video(db: sqlite3.Connection, video_id: str, status: str, reason: str | None = None) -> None:
    with db:
        db.execute("UPDATE videos SET status = ?, reason = ? WHERE id = ?", (status, reason, video_id))


def drop_matches(db: sqlite3.Connection, source: str) -> int:
    """Delete a source's saved matches (with their racks, pots and shots): an earlier analysis found a table that
    analyzing it again does not. Returns how many."""
    with db:
        return db.execute("DELETE FROM matches WHERE source = ?", (source,)).rowcount


def save_video(db: sqlite3.Connection, v: dict) -> None:
    """v: discover.check() output."""
    with db:
        db.execute("INSERT OR REPLACE INTO videos VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                   (v["id"], v["url"], v.get("title"), v.get("channel"), v.get("duration"), v.get("query"),
                    datetime.datetime.now().isoformat(timespec="seconds"), v.get("stillness"), v.get("balls"),
                    v["status"], v.get("reason"), v.get("ranks")))
