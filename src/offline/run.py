"""One command from a video to saved stats: download, cut, record, analyze, save.

    python src/offline/run.py --url "https://www.youtube.com/watch?v=..." --players "A" "B" --start 10:00 --end 18:00
    python src/offline/run.py --video data/raw/pool12.mp4 --players "A" "B" --corners "598,408 1038,408 1212,893 403,893"

Without --corners the table's corners are found from the picture (preprocessing/table_finder.py); a frame with the
found table outlined is saved in outputs/corners/ to check by eye. --click shows a frame instead: click the 4 table
corners (any order), then press a key. The corners are printed so they can be passed next time. A recording of the same video with the same corners is
reused (--rerecord records again), so changes to the analysis are cheap to re-run.

Without --score-boxes the scoreboard is read (offline/board.py): its two score boxes give each rack's winner, and the
names beside them are the players when --players is not given (player A: the top or left score). Two players named
in the video's title ("A (G) - B (H)", "A VS B") replace the board's names, which OCR may misread or cut short, with
the ranks written after them.
"""
import argparse
import contextlib
import io
import os
import shutil
import subprocess
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from offline import board, discover, players, scoreboard, shots, store  # noqa: E402
from offline.analyze import analyze  # noqa: E402
from offline.record import parse_corners, record  # noqa: E402
from offline.score import load_record  # noqa: E402
from preprocessing import table_finder  # noqa: E402

GAMES = {"9ball": 9, "10ball": 10}  # object balls in a full rack
RAW = os.path.join("data", "raw")
RECORDS = os.path.join("outputs", "records")
CORNERS = os.path.join("outputs", "corners")
DB = os.path.join("data", "stats.db")
# A whole video whose racks look like these was not seen right (a wrong table outline, a broadcast cutting between
# cameras), and is not saved. Of 60 crawled videos the right ones had 7.1 pots per rack or more and a rack every
# 16 minutes of video or less; the wrong ones 0-5 pots per rack, or one rack in 21-161 minutes.
MIN_POTS_PER_RACK = 6
MAX_MINUTES_PER_RACK = 20
# A video over EARLY_MINUTES * 1.5 long is given up after its first EARLY_MINUTES when they hold no rack, or under
# EARLY_POTS_PER_RACK pots per rack. On 866 crawled videos this gave up 69 of the 148 not saved (75 hours of
# recording spared) and 7 of the 712 saved: long livestreams that wait over half an hour before play.
EARLY_MINUTES = 30
EARLY_POTS_PER_RACK = 3


def doubtful(racks: list, minutes: float) -> str | None:
    """Why a whole video's racks cannot be right, or None."""
    if not racks:
        return "no rack found"
    pots = sum(len(r["pots"]) for r in racks) / len(racks)
    if pots < MIN_POTS_PER_RACK:
        return f"{pots:.1f} pots per rack (a wrong table outline, or another camera?)"
    if minutes / len(racks) > MAX_MINUTES_PER_RACK:
        return f"{len(racks)} racks in {minutes:.0f} minutes (a wrong table outline?)"
    return None


def give_up_early(rec: str) -> None:
    """Called by record() once EARLY_MINUTES are recorded: SystemExit("not saved: ...") if they look wrong."""
    header, frames = load_record(rec)
    fps = header.get("fps") or 30.0
    if header["frame_count"] / fps / 60 < EARLY_MINUTES * 1.5:
        return
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            racks = analyze(frames, None, fps)
    except Exception:  # noqa: BLE001 (too little seen to judge: record on)
        return
    pots = sum(len(r["pots"]) for r in racks)
    if not racks or pots / len(racks) < EARLY_POTS_PER_RACK:
        raise SystemExit(f"not saved: {len(racks)} racks, {pots} pots in the first {EARLY_MINUTES} minutes "
                         f"(a wrong table outline, or another camera?)")


def parse_time(text: str) -> float:
    """'90', '1:30' or '1:01:30' -> seconds."""
    s = 0.0
    for part in text.split(":"):
        s = s * 60 + float(part)
    return s


def download(url: str, start: float | None = None, end: float | None = None, browser: str | None = None) -> tuple:
    """Download a video (best mp4 up to 720p, no audio) into data/raw; only [start, end) seconds when given (a
    clip of a long stream, cut by ffmpeg as it downloads). With a browser ("firefox"), its signed-in cookies are
    sent (YouTube asks many downloads in a row to sign in). Returns (path, title)."""
    import yt_dlp
    from yt_dlp.utils import download_range_func
    part = "" if start is None and end is None else f"_{int(start or 0)}-{int(end) if end is not None else 'end'}"
    opts = {"format": "bv*[height<=720][ext=mp4]/b[height<=720][ext=mp4]/b", "outtmpl": os.path.join(RAW, f"%(id)s{part}.%(ext)s"),
            "quiet": True, "noprogress": True, "ffmpeg_location": shutil.which("ffmpeg"),
            # pieces fetched side by side (one connection is slow); a dropped connection is retried, not the video lost
            "concurrent_fragment_downloads": 4, "retries": 20, "fragment_retries": 20, "socket_timeout": 60}
    if browser:
        opts["cookiesfrombrowser"] = (browser,)
    if shutil.which("node"):  # YouTube's JS challenges: without them a signed-in download gets no video formats
        opts["js_runtimes"] = {"node": {}}
    if part:
        opts["download_ranges"] = download_range_func(None, [(start or 0, end if end is not None else float("inf"))])
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=True)
        return ydl.prepare_filename(info), discover.title_of(info)


def cut(video: str, start: float, end: float | None) -> str:
    """Copy [start, end) seconds of a video into its own file, without re-encoding (seconds, not minutes). The cut
    snaps to the keyframe before start, so it may begin up to a couple of seconds early."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise SystemExit("ffmpeg not found on PATH (install it, then open a new terminal)")
    stem = os.path.splitext(os.path.basename(video))[0]
    out = os.path.join(RAW, f"{stem}_{int(start)}-{int(end) if end is not None else 'end'}.mp4")
    if not os.path.exists(out):
        cmd = [ffmpeg, "-v", "error", "-y", "-ss", str(start)] + (["-to", str(end)] if end is not None else [])
        subprocess.run(cmd + ["-i", video, "-c", "copy", "-an", out], check=True)
    return out


def pick_corners(video: str) -> list:
    """Show a frame from a third of the way in (past any title card); the user clicks the 4 table corners."""
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) // 3)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise SystemExit(f"Cannot read a frame of {video}")
    pts, title = [], "Click the 4 table corners, then press a key"

    def click(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            pts.append((x, y))
            cv2.circle(frame, (x, y), 6, (0, 0, 255), -1)
            cv2.imshow(title, frame)

    cv2.imshow(title, frame)
    cv2.setMouseCallback(title, click)
    while not (cv2.waitKey(50) != -1 and len(pts) == 4):
        if cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
            raise SystemExit("window closed before 4 corners were clicked")
    cv2.destroyAllWindows()
    return pts


def find_corners(video: str) -> list:
    """The table's corners found from the picture; saves the frame with the table outlined in CORNERS."""
    frames = table_finder.sample_frames(video)
    if not frames:
        raise SystemExit(f"Cannot read frames of {video}")
    corners = table_finder.checked_corners(frames)
    os.makedirs(CORNERS, exist_ok=True)
    check = os.path.join(CORNERS, os.path.splitext(os.path.basename(video))[0] + ".jpg")
    cv2.imwrite(check, table_finder.draw(frames[len(frames) // 2], corners))
    if not table_finder.plausible(corners, frames[0].shape):
        raise SystemExit(f"table not found: the outline in {check} is no table (give --corners, or --click)")
    print(f"table found; check the outline in {check} (if it is wrong: --click, or --corners)")
    return corners


def read_board(video: str) -> dict:
    """The scoreboard's score boxes and names, read from the picture (empty when no board is found)."""
    found = board.find(video) or {}
    if found.get("boxes"):
        print(f"scoreboard found: --score-boxes \"{' '.join(','.join(map(str, b)) for b in found['boxes'])}\"  "
              f"names {found['names']}, race to {found['race_to']}")
    else:
        print("no scoreboard found: rack winners unknown (give --score-boxes)")
    return found


def main() -> None:
    a = argparse.ArgumentParser(description="Download, record, analyze and save one match video")
    src = a.add_mutually_exclusive_group(required=True)
    src.add_argument("--url", help="video page to download (YouTube and others yt-dlp supports)")
    src.add_argument("--video", help="local video file")
    a.add_argument("--players", nargs=2, metavar=("A", "B"),
                   help="the two players, A's score on top (or left) of the board (else read from the board)")
    a.add_argument("--game", choices=sorted(GAMES), help="counts balls potted on a break shown from another camera")
    a.add_argument("--start", help="cut from here (s, m:ss or h:mm:ss)")
    a.add_argument("--end", help="cut up to here")
    a.add_argument("--corners", help="4 table corners in image px: 'x,y x,y x,y x,y' (else found from the picture)")
    a.add_argument("--click", action="store_true", help="click the 4 table corners on a frame instead of finding them")
    a.add_argument("--score-boxes", help="the scoreboard's score digits of player A then B, in image px: "
                                         "'x1,y1,x2,y2 x1,y1,x2,y2' (same order as --players); gives each rack's winner "
                                         "(else found on the board)")
    a.add_argument("--view", choices=("end", "side"), help="where the camera stands (else guessed from the table's shape)")
    a.add_argument("--cookies-from-browser", metavar="BROWSER",
                   help="download with this browser's cookies (firefox; Chrome and Edge cannot be read)")
    a.add_argument("--rerecord",action="store_true", help="record again even if a recording exists")
    a.add_argument("--db", default=DB)
    args = a.parse_args()

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # titles and names are often Vietnamese
    os.makedirs(RAW, exist_ok=True)
    source, title = args.url or args.video, None
    video = args.video
    start = parse_time(args.start) if args.start else 0.0
    end = parse_time(args.end) if args.end else None
    if args.url:
        print(f"downloading {args.url}")
        video, title = download(args.url, start if args.start else None, end, args.cookies_from_browser)
        print(f"title: {title}")
    elif args.start or args.end:
        video = cut(video, start, end)
    print(f"video: {video}")

    corners = parse_corners(args.corners) if args.corners else pick_corners(video) if args.click else find_corners(video)
    print(f"corners: --corners \"{' '.join(f'{x},{y}' for x, y in corners)}\"")
    view = args.view or table_finder.guess_view(corners)
    print(f"view: {view}")

    rec = os.path.join(RECORDS, os.path.splitext(os.path.basename(video))[0] + ".jsonl")
    same = os.path.exists(rec) and [tuple(c) for c in load_record(rec)[0]["corners"]] == [tuple(c) for c in corners] \
        and load_record(rec)[0].get("view", "end") == view
    if args.rerecord or not same:
        print(f"recording -> {rec}")
        whole = not (args.start or args.end)
        record(video, corners, rec, view, check_at=EARLY_MINUTES * 60 if whole else None,
               stop_if=give_up_early if whole else None)
    else:
        print(f"reusing {rec} (same corners)")
    header, frames = load_record(rec)
    racks = analyze(frames, GAMES.get(args.game), header.get("fps"))
    if not (args.start or args.end):  # a clip may hold a single rack, or part of one
        why = doubtful(racks, header["frame_count"] / header["fps"] / 60)
        if why:
            raise SystemExit(f"not saved: {why}; check the outline in {os.path.join(CORNERS, os.path.basename(rec)[:-6])}.jpg")
    boxes, names = scoreboard.parse_boxes(args.score_boxes) if args.score_boxes else None, args.players
    found = read_board(video) if not boxes or not names else {}
    boxes = boxes or found.get("boxes")
    ranks = [None, None]
    if not names:
        read = found.get("names") if found.get("boxes") else None
        names, ranks, ordered = board.from_title(title, read or [None, None])
        if not all(names):
            names = None
        elif names != read:
            print(f"players from the title: {names[0]} - {names[1]}"
                  + ("" if ordered else " (the board does not say which is A: the title's order is taken)"))
        if names and not any(ranks) and ordered and any(found.get("ranks") or []):
            ranks = found["ranks"]  # shown on the board after the names
    else:  # names given: only the title's ranks, when its names say whose they are
        _, title_ranks, ordered = board.from_title(title, names)
        ranks = title_ranks if ordered else ranks
    if any(ranks):
        print(f"ranks: {names[0]} {ranks[0]}, {names[1]} {ranks[1]}")
    if boxes:
        thumbs = scoreboard.sample(video, boxes, {fr["f"] for fr in frames})
        winners, missed = scoreboard.assign(racks, scoreboard.changes(*thumbs))
        for r, w in zip(racks, winners):
            r["winner"] = None if w is None else "AB"[w]
        missed = board.real_points(video, boxes, missed)  # read: the board shown or hidden is no point
        if missed:
            print(f"the board's score changed {len(missed)} times where no rack found ends (frames {missed}): "
                  f"racks missed")
        # names come from the winners; in 9-ball a turn passes only where it is seen (a miss, a foul)
        players.attribute(frames, racks, header["fps"], header["corners"], turns=args.game == "9ball")
    for r in racks:
        r["innings"] = shots.innings(shots.rack_shots(frames, r))
    names = names or ("A", "B")
    for k, r in enumerate(racks, 1):
        on_break = sum(1 for p in r["pots"] if p["on_break"])
        won = r.get("winner")
        who = "" if won is None else f", won by {names['AB'.index(won)]}"
        by = [p.get("by") for p in r["pots"] if not p["on_break"]]
        split = "" if not any(by) else " (" + ", ".join(f"{names[i]} {by.count(c)}" for i, c in enumerate("AB")) + ")"
        print(f"rack {k}: break {r['break']} end {r['end']}  {on_break} potted on the break, "
              f"{len(r['pots']) - on_break} in play{split}{who}")
    for who, st in sorted(shots.player_stats([r["innings"] for r in racks]).items(), key=lambda kv: str(kv[0])):
        name = "?" if who is None else names["AB".index(who)]
        print(f"{name}: {st['innings']} innings, {st['shots']} shots, {st['pots']} pots, {st['misses']} misses, "
              f"{st['fouls']} fouls")

    hc = board.title_handicap(title)
    os.makedirs(os.path.dirname(args.db) or ".", exist_ok=True)
    db = store.connect(args.db)
    mid = store.save_match(db, {"source": source, "video": video, "title": title,
                                "players": None if names == ("A", "B") else names, "ranks": ranks,
                                "racks_missed": len(missed) if boxes else None,
                                "level": ",".join(discover.title_level(title)) or None,
                                "handicap": ",".join(map(str, hc["balls"])) if hc else None,
                                "handicap_by": board.handicap_side(hc["giver"], list(names or [])) if hc else None,
                                "clip_start": start, "fps": header["fps"]}, racks)
    db.close()
    print(f"saved match {mid} ({len(racks)} racks, {sum(len(r['pots']) for r in racks)} pots) to {args.db}")
    if args.url and not (args.start or args.end):  # a whole downloaded video (~1.3 GB): the record and stats are kept
        os.remove(video)


if __name__ == "__main__":
    main()
