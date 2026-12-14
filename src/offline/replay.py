"""A saved match's 2D replay: the balls on the table seen from above, frame by frame, with its racks and shots.

    python src/offline/replay.py --video eg4QbpnMFSM [--racks 3-5] [--db data/stats.db]

Writes outputs/replays/<video>.html, one file to open in a browser: play, pause, speed, step to the next or previous
shot (arrow keys) or rack ([ and ]), the cue ball's path since the shot began, and a link to that moment of the video.
Each shot that ended an inning with no pot and no foul can be labeled by hand: S safety, M miss, U unsure, N the next
one not labeled. Labels are kept in the browser and saved with the "lưu nhãn" button as <video>.json, to put in
groundtruth/shots/ (the truth to score a safety finder against).
Positions are the recording's (outputs/records/<video>.jsonl); racks, shots and pots are the saved match's. A long
match makes a big file: --racks keeps a few racks.
"""
import argparse
import json
import os
import sqlite3
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from offline.score import load_record  # noqa: E402

RECORDS, OUT, DB = "outputs/records", "outputs/replays", "data/stats.db"
GREY = 0x888888  # a ball with no color read


def frame_rows(frames: list) -> list:
    """[[f, x, y, color, x, y, color, ...]] per recorded frame: each ball in table px (1000 x 500), its color as
    0xRRGGBB, -1 for the cue ball."""
    labs = [b[8:11] for fr in frames for b in fr["balls"] if b[6] != "cueball" and None not in b[8:11]]
    rgb = cv2.cvtColor(np.uint8([labs]), cv2.COLOR_LAB2RGB)[0].tolist() if labs else []
    colors = iter(r << 16 | g << 8 | b for r, g, b in rgb)
    rows = []
    for fr in frames:
        row = [fr["f"]]
        for b in fr["balls"]:
            cue = b[6] == "cueball"
            row += [round(b[0]), round(b[1]), -1 if cue else GREY if None in b[8:11] else next(colors)]
        rows.append(row)
    return rows


def saved_match(db: sqlite3.Connection, video_id: str) -> dict | None:
    """The latest saved match of this video: names, source, clip start, racks, shots and pots."""
    rows = [r for r in db.execute("SELECT id, video, source, player_a, player_b, clip_start FROM matches ORDER BY id")
            if os.path.splitext(os.path.basename(r[1].replace("\\", "/")))[0] == video_id]
    if not rows:
        return None
    mid, _, source, a, b, clip_start = rows[-1]
    return {"names": [a or "A", b or "B"], "source": source, "clip_start": clip_start,
            "racks": [dict(zip(("rack", "start", "break", "end", "winner"), r)) for r in db.execute(
                "SELECT rack, start_frame, break_frame, end_frame, winner FROM racks WHERE match_id=? ORDER BY rack",
                (mid,))],
            "shots": [dict(zip(("rack", "shot", "inning", "frame", "by", "pots", "foul"), r)) for r in db.execute(
                "SELECT rack, shot, inning, frame, by, pots, foul FROM shots WHERE match_id=? ORDER BY rack, shot",
                (mid,))],
            "pots": [dict(zip(("rack", "frame", "on_break", "by"), r)) for r in db.execute(
                "SELECT rack, frame, on_break, by FROM pots WHERE match_id=? ORDER BY frame", (mid,))]}


def keep_racks(match: dict, frames: list, first: int, last: int) -> tuple:
    """The match and frames cut to racks first..last (1-based)."""
    racks = [r for r in match["racks"] if first <= r["rack"] <= last]
    lo, hi = racks[0]["start"], racks[-1]["end"]
    return (dict(match, racks=racks, shots=[s for s in match["shots"] if first <= s["rack"] <= last],
                 pots=[p for p in match["pots"] if first <= p["rack"] <= last]),
            [fr for fr in frames if lo <= fr["f"] <= hi])


def main() -> None:
    a = argparse.ArgumentParser(description="Write a saved match's 2D replay as one HTML file")
    a.add_argument("--video", required=True, help="the video's id: outputs/records/<id>.jsonl")
    a.add_argument("--racks", help="only these racks: '3' or '3-5'")
    a.add_argument("--db", default=DB)
    args = a.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    header, frames = load_record(os.path.join(RECORDS, args.video + ".jsonl"))
    match = saved_match(sqlite3.connect(args.db), args.video)
    if match is None:
        sys.exit(f"no saved match of {args.video} in {args.db}")
    if args.racks:
        first, _, last = args.racks.partition("-")
        match, frames = keep_racks(match, frames, int(first), int(last or first))
    data = dict(match, video=args.video, fps=header["fps"], frames=frame_rows(frames))
    os.makedirs(OUT, exist_ok=True)
    out = os.path.join(OUT, args.video + (f"_racks{args.racks}" if args.racks else "") + ".html")
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "replay.html"), encoding="utf-8") as f:
        page = f.read().replace("__DATA__", json.dumps(data, separators=(",", ":")))
    with open(out, "w", encoding="utf-8") as f:
        f.write(page)
    print(f"{out} ({len(match['racks'])} racks, {len(match['shots'])} shots, {len(frames)} frames, "
          f"{os.path.getsize(out) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
