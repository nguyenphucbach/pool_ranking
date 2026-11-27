"""Analyze the videos discover.py queued: each "candidate" goes through run.py, then is marked "analyzed" or "failed".

    python src/offline/crawl.py              # every candidate, oldest found first
    python src/offline/crawl.py --limit 1    # only the next one

run.py does the rest (download, table corners, recording, scoreboard, names, ranks from the title, saving to the
database). Each video runs in a process of its own, so one that fails does not stop the others; its output is kept
in outputs/logs/crawl/<id>.log. A video takes about as long to record as to watch, or more (GPU).
"""
import argparse
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from offline import store  # noqa: E402
from offline.discover import plain  # noqa: E402

LOGS = os.path.join("outputs", "logs", "crawl")
RUN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "run.py")


def game_of(title: str) -> str | None:
    """'9ball' or '10ball' when the title says which ("POOL 9 BI", "9 - BALL OPEN", "10-ball"), else None."""
    m = re.search(r"\b(9|10)\s*-?\s*(bi|ball)\b", plain(title or ""))
    return f"{m.group(1)}ball" if m else None


def command(video: dict, db_path: str) -> list:
    """run.py's arguments for a queued video."""
    cmd = [sys.executable, RUN, "--url", video["url"], "--db", db_path]
    game = game_of(video.get("title"))
    return cmd + ["--game", game] if game else cmd


def last_line(text: str) -> str:
    """The last line that says something (an error's last line names it)."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return lines[-1][:200] if lines else ""


def main() -> None:
    a = argparse.ArgumentParser(description="Analyze the candidate videos discover.py found")
    a.add_argument("--limit", type=int, help="at most this many videos")
    a.add_argument("--db", default="data/stats.db")
    args = a.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # titles are often Vietnamese

    db = store.connect(args.db)
    queue = store.videos_to_analyze(db, args.limit)
    print(f"{len(queue)} videos to analyze")
    os.makedirs(LOGS, exist_ok=True)
    for k, v in enumerate(queue, 1):
        print(f"[{k}/{len(queue)}] {v['id']} {v['title'][:70]}", flush=True)
        log = os.path.join(LOGS, f"{v['id']}.log")
        env = dict(os.environ, PYTHONIOENCODING="utf-8")
        done = subprocess.run(command(v, args.db), capture_output=True, text=True, encoding="utf-8",
                              errors="replace", env=env)
        with open(log, "w", encoding="utf-8") as f:
            f.write(done.stdout + done.stderr)
        if done.returncode == 0:
            store.mark_video(db, v["id"], "analyzed")
            print(f"    analyzed: {last_line(done.stdout)}")
        else:
            store.mark_video(db, v["id"], "failed", last_line(done.stderr) or last_line(done.stdout))
            print(f"    failed (see {log}): {last_line(done.stderr)}")
    db.close()


if __name__ == "__main__":
    main()
