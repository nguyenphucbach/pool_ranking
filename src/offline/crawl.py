"""Analyze the videos discover.py queued: each "candidate" goes through run.py, then is marked "analyzed" or "failed".

    python src/offline/crawl.py              # every candidate, oldest found first
    python src/offline/crawl.py --limit 1    # only the next one
    python src/offline/crawl.py --until 07:00   # no new video after 7 in the morning (a night's run)

run.py does the rest (download, table corners, recording, scoreboard, names, ranks from the title, saving to the
database). Each video runs in a process of its own, so one that fails does not stop the others; its output is kept
in outputs/logs/crawl/<id>.log. JOBS videos run at once.
"""
import argparse
import ctypes
import datetime
import os
import re
import socket
import subprocess
import sys
import time

import psutil

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from offline import store  # noqa: E402
from offline.discover import plain, professional, title_level, title_ranks  # noqa: E402

LOGS = os.path.join("outputs", "logs", "crawl")
IN_A_ROW = 3  # this many videos failing one after another is the machine, not the videos: they are queued again
VIDEO_FAULTS = ("table not found", "not saved:")  # failures of the video itself, never the machine's
NET_FAULTS = ("Failed to resolve", "getaddrinfo failed", "timed out", "Connection reset", "Connection aborted",
              "Network is unreachable", "Remote end closed")
RUN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "run.py")
# Videos analyzed at once. One video keeps one CPU core busy and leaves the GPU mostly idle, so several run side by
# side about as fast as one alone (8 cores, 8 GB of GPU memory)
JOBS = 5
POLL = 5  # seconds between looks at the running videos
LOCK = os.path.join("outputs", "crawl.pid")  # the running crawl's process id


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


def ranked_first(queue: list, success: dict | None = None) -> list:
    """The videos whose title gives ranks A-K (the players' or the match's) first, professionals' (no rank) last: a
    match whose players' rank is known is worth the most to learning what each rank plays like. Within each part,
    with success (channel -> share of its videos that gave a match, store.channel_success), the channels whose
    videos give a match most often first (a broadcast with replays and other cameras fails); else in queue order."""
    success = success or {}

    def key(v):
        ranked = title_ranks(v["title"]) or title_level(v["title"]) not in ([], ["QG"])
        return 0 if ranked else 2 if professional(v["title"]) else 1, -success.get(v.get("channel"), 0.5)
    return sorted(queue, key=key)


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


def online() -> bool:
    """YouTube can be reached."""
    try:
        socket.create_connection(("www.youtube.com", 443), timeout=10).close()
        return True
    except OSError:
        return False


def wait_online() -> None:
    """Wait while the internet is down (the videos that failed on it are queued again)."""
    told = False
    while not online():
        if not told:
            print(f"{datetime.datetime.now():%H:%M} no internet: waiting for it", flush=True)
            told = True
        time.sleep(60)
    if told:
        print(f"{datetime.datetime.now():%H:%M} internet back", flush=True)


def wait_turn() -> None:
    """Wait while another crawl runs (one started by hand still going when the night's starts): both would take
    the same videos. Then this one is the running crawl."""
    told = False
    while True:
        try:
            with open(LOCK) as f:
                pid = int(f.read())
        except (OSError, ValueError):
            break
        if pid == os.getpid() or not psutil.pid_exists(pid):
            break
        if not told:
            print(f"waiting for the crawl already running (process {pid}) to end", flush=True)
            told = True
        time.sleep(60)
    os.makedirs(os.path.dirname(LOCK) or ".", exist_ok=True)
    with open(LOCK, "w") as f:
        f.write(str(os.getpid()))


def main() -> None:
    a = argparse.ArgumentParser(description="Analyze the candidate videos discover.py found")
    a.add_argument("--limit", type=int, help="at most this many videos")
    a.add_argument("--until", help="HH:MM: start no new video after this time (one takes about 40 minutes)")
    a.add_argument("--db", default="data/stats.db")
    a.add_argument("--cookies-from-browser", metavar="BROWSER", help="download with this browser's cookies (firefox)")
    a.add_argument("--jobs", type=int, default=JOBS, help="videos analyzed at once")
    a.add_argument("--first", metavar="TEXT", default="facebook.com", help="the videos whose page address has this in it first "
                   "(default facebook.com: the Facebook ones are tried first for now; \"\" for none)")
    args = a.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # titles are often Vietnamese
    stop = deadline(args.until, datetime.datetime.now()) if args.until else None
    keep_awake()

    why = ready()
    if why:
        sys.exit(f"cannot analyze anything: {why}")
    wait_turn()
    db = store.connect(args.db)
    queue = ranked_first(store.videos_to_analyze(db), store.channel_success(db))
    if args.first:
        queue = sorted(queue, key=lambda v: args.first not in v["url"])
    queue = queue[:args.limit]
    streak = []
    tries = {}  # video -> times its download failed on the internet this run
    faults = {}  # channel -> its videos in a row that were no fixed-camera pool match (a carom club's, say)
    print(f"{len(queue)} videos to analyze, {args.jobs} at a time")
    os.makedirs(LOGS, exist_ok=True)
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    running, k, stopping = {}, 0, False  # process -> (video, log, error log)
    while running or (k < len(queue) and not stopping):
        while len(running) < args.jobs and k < len(queue) and not stopping:
            if stop and datetime.datetime.now() >= stop:
                print(f"stopping: it is past {args.until} ({len(queue) - k} videos left for next time)")
                stopping = True
                break
            v, k = queue[k], k + 1
            if faults.get(v.get("channel"), 0) >= IN_A_ROW:  # left a candidate: tried again next run
                print(f"    {v['id']} skipped: {IN_A_ROW} videos of its channel in a row were no fixed-camera pool match")
                continue
            print(f"[{k}/{len(queue)}] {datetime.datetime.now():%H:%M} {v['id']} {v['title'][:70]}", flush=True)
            log = os.path.join(LOGS, f"{v['id']}.log")
            out, err = open(log, "w", encoding="utf-8"), open(log + ".err", "w", encoding="utf-8")
            p = subprocess.Popen(command(v, args.db, args.cookies_from_browser), stdout=out, stderr=err, env=env)
            out.close()
            err.close()
            running[p] = (v, log)
        for p in [p for p in running if p.poll() is not None]:
            v, log = running.pop(p)
            with open(log, encoding="utf-8", errors="replace") as f:
                stdout = f.read()
            with open(log + ".err", encoding="utf-8", errors="replace") as f:
                stderr = f.read()
            with open(log, "a", encoding="utf-8") as f:
                f.write(stderr)
            os.remove(log + ".err")
            if p.returncode == 0:
                store.mark_video(db, v["id"], "analyzed")
                print(f"    {v['id']} analyzed: {last_line(stdout)}", flush=True)
                streak = []
                faults[v.get("channel")] = 0
                continue
            print(f"    {v['id']} failed (see {log}): {last_line(stderr)}", flush=True)
            if any(f in stderr for f in NET_FAULTS):  # the internet, not the video nor the machine: try it again later
                store.mark_video(db, v["id"], "candidate")
                tries[v["id"]] = tries.get(v["id"], 0) + 1
                if tries[v["id"]] < IN_A_ROW:  # one that keeps timing out waits for the next run
                    queue.append(v)
                wait_online()
                continue
            if last_line(stderr).startswith(VIDEO_FAULTS):  # the machine worked: the video is no fixed-camera match
                store.mark_video(db, v["id"], "failed", last_line(stderr))
                dropped = store.drop_matches(db, v["url"])  # an earlier run's numbers, from a table found wrong
                if dropped:
                    print(f"    {v['id']}: deleted its {dropped} match(es) saved by an earlier run", flush=True)
                streak = []
                if v.get("channel"):
                    faults[v["channel"]] = faults.get(v["channel"], 0) + 1
                continue
            if len(streak) >= IN_A_ROW:  # the machine is failing: the ones still running when it stopped too
                store.mark_video(db, v["id"], "candidate")
                continue
            store.mark_video(db, v["id"], "failed", last_line(stderr) or last_line(stdout))
            streak.append(v["id"])
            if len(streak) >= IN_A_ROW:
                for i in streak:
                    store.mark_video(db, i, "candidate")
                print(f"stopping: {IN_A_ROW} videos failed in a row, queued again (the machine, not the videos?)")
                stopping = True
        time.sleep(POLL)
    db.close()


if __name__ == "__main__":
    main()
