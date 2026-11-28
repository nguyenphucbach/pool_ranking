"""Analyze the videos discover.py queued: each "candidate" goes through run.py, then is marked "analyzed" or "failed".

    python src/offline/crawl.py              # every candidate, oldest found first
    python src/offline/crawl.py --limit 1    # only the next one
    python src/offline/crawl.py --until 07:00   # no new video after 7 in the morning (a night's run)

run.py does the rest (download, table corners, recording, scoreboard, names, ranks from the title, saving to the
database). Each video runs in a process of its own, so one that fails does not stop the others; its output is kept
in outputs/logs/crawl/<id>.log. A video takes about as long to record as to watch, or more (GPU).
"""
import argparse
import ctypes
import datetime
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from offline import store  # noqa: E402
from offline.discover import plain  # noqa: E402

LOGS = os.path.join("outputs", "logs", "crawl")
IN_A_ROW = 3  # this many videos failing one after another is the machine, not the videos: they are queued again
RUN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "run.py")


def game_of(title: str) -> str | None:
    """'9ball' or '10ball' when the title says which ("POOL 9 BI", "9 - BALL OPEN", "10-ball"), else None."""
    m = re.search(r"\b(9|10)\s*-?\s*(bi|ball)\b", plain(title or ""))
    return f"{m.group(1)}ball" if m else None


def command(video: dict, db_path: str, browser: str | None = None) -> list:
    """run.py's arguments for a queued video."""
    cmd = [sys.executable, RUN, "--url", video["url"], "--db", db_path]
    game = game_of(video.get("title"))
    if game:
        cmd += ["--game", game]
    return cmd + ["--cookies-from-browser", browser] if browser else cmd


def deadline(until: str, now: datetime.datetime) -> datetime.datetime:
    """The next time the clock shows `until` ("HH:MM") after `now`: "07:00" at 23:00 is tomorrow morning."""
    h, m = (int(v) for v in until.split(":"))
    at = now.replace(hour=h, minute=m, second=0, microsecond=0)
    return at if at > now else at + datetime.timedelta(days=1)


def keep_awake() -> None:
    """Windows: no sleeping while this process runs (it ends with the process; nothing is changed in the settings).
    A closed lid can still put a laptop to sleep, as its power settings say."""
    if sys.platform == "win32":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED


def ready() -> str | None:
    """None if the libraries a video needs load (YOLO's torch, the board's EasyOCR), else why not."""
    done = subprocess.run([sys.executable, "-c", "import torch, easyocr"], capture_output=True, text=True,
                          encoding="utf-8", errors="replace")
    return None if done.returncode == 0 else last_line(done.stderr)


def last_line(text: str) -> str:
    """The last line that says something (an error's last line names it)."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return lines[-1][:200] if lines else ""


def main() -> None:
    a = argparse.ArgumentParser(description="Analyze the candidate videos discover.py found")
    a.add_argument("--limit", type=int, help="at most this many videos")
    a.add_argument("--until", help="HH:MM: start no new video after this time (one takes about 40 minutes)")
    a.add_argument("--db", default="data/stats.db")
    a.add_argument("--cookies-from-browser", metavar="BROWSER", help="download with this browser's cookies (firefox)")
    args = a.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # titles are often Vietnamese
    stop = deadline(args.until, datetime.datetime.now()) if args.until else None
    keep_awake()

    why = ready()
    if why:
        sys.exit(f"cannot analyze anything: {why}")
    db = store.connect(args.db)
    queue = store.videos_to_analyze(db, args.limit)
    streak = []
    print(f"{len(queue)} videos to analyze")
    os.makedirs(LOGS, exist_ok=True)
    for k, v in enumerate(queue, 1):
        if stop and datetime.datetime.now() >= stop:
            print(f"stopping: it is past {args.until} ({len(queue) - k + 1} videos left for next time)")
            break
        print(f"[{k}/{len(queue)}] {datetime.datetime.now():%H:%M} {v['id']} {v['title'][:70]}", flush=True)
        log = os.path.join(LOGS, f"{v['id']}.log")
        env = dict(os.environ, PYTHONIOENCODING="utf-8")
        done = subprocess.run(command(v, args.db, args.cookies_from_browser), capture_output=True, text=True, encoding="utf-8",
                              errors="replace", env=env)
        with open(log, "w", encoding="utf-8") as f:
            f.write(done.stdout + done.stderr)
        if done.returncode == 0:
            store.mark_video(db, v["id"], "analyzed")
            print(f"    analyzed: {last_line(done.stdout)}")
            streak = []
            continue
        store.mark_video(db, v["id"], "failed", last_line(done.stderr) or last_line(done.stdout))
        print(f"    failed (see {log}): {last_line(done.stderr)}")
        streak.append(v["id"])
        if len(streak) >= IN_A_ROW:
            for i in streak:
                store.mark_video(db, i, "candidate")
            print(f"stopping: {IN_A_ROW} videos failed in a row, queued again (the machine, not the videos?)")
            break
    db.close()


if __name__ == "__main__":
    main()
