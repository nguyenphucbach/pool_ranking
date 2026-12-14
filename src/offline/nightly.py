"""One night's run: find new videos (discover.py; with Firefox's cookies, also the Facebook pages' new videos,
facebook.py), then analyze queued ones until morning (crawl.py --until).

    python src/offline/nightly.py                   # analyze until the queue is empty (or the window is closed)
    python src/offline/nightly.py --until 06:30     # start no new video after 06:30

When a crawl is already running (an earlier start that has not ended), this start does nothing: the running one goes
on, and the new videos are found by the next start after it ends.

Meant to be started every night by Windows Task Scheduler (see README). The machine is kept awake while it runs.
Everything it prints goes to outputs/logs/nightly/<date>.log as well.
"""
import argparse
import datetime
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from offline.crawl import LOCK, keep_awake  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
LOGS = os.path.join("outputs", "logs", "nightly")


def crawl_running() -> bool:
    """Whether the process crawl.py's lock file names is still running."""
    import psutil
    try:
        with open(LOCK) as f:
            return psutil.pid_exists(int(f.read()))
    except (OSError, ValueError):
        return False


def step(cmd: list, log) -> int:
    """Run a step, its output going both to the screen and to the night's log; its exit code."""
    log.write(f"\n=== {datetime.datetime.now():%Y-%m-%d %H:%M} {' '.join(cmd[1:])}\n")
    log.flush()
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                          errors="replace", env=env) as p:
        for line in p.stdout:
            sys.stdout.write(line)
            log.write(line)
            log.flush()
    return p.returncode


def main() -> None:
    a = argparse.ArgumentParser(description="Find new videos, then analyze queued ones until morning")
    a.add_argument("--until", help="HH:MM: start no new video after this time (default: never stop)")
    a.add_argument("--per-query", type=int, default=20, help="search results looked at per search")
    a.add_argument("--db", default="data/stats.db")
    a.add_argument("--cookies-from-browser", metavar="BROWSER", help="download with this browser's cookies (firefox)")
    args = a.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    os.chdir(os.path.dirname(os.path.dirname(HERE)))  # the project folder, whoever started this
    if crawl_running():
        print("a crawl is already running: it goes on, nothing new started")
        return
    keep_awake()
    os.makedirs(LOGS, exist_ok=True)
    with open(os.path.join(LOGS, f"{datetime.date.today()}.log"), "a", encoding="utf-8") as log:
        py = sys.executable
        step([py, os.path.join(HERE, "discover.py"), "--per-query", str(args.per_query), "--db", args.db], log)
        cookies = ["--cookies-from-browser", args.cookies_from_browser] if args.cookies_from_browser else []
        if args.cookies_from_browser == "firefox" and os.path.exists(os.path.join("data", "facebook_pages.txt")):
            # Facebook: the listed pages' new videos (a signed-in browser reads them), then checked like the rest
            step([py, os.path.join(HERE, "facebook.py")], log)
            step([py, os.path.join(HERE, "discover.py"), "--urls-file", os.path.join("data", "facebook_links.txt"),
                  "--db", args.db] + cookies, log)
        until = ["--until", args.until] if args.until else []
        step([py, os.path.join(HERE, "crawl.py"), "--db", args.db] + until + cookies, log)
        log.write(f"=== {datetime.datetime.now():%Y-%m-%d %H:%M} done\n")


if __name__ == "__main__":
    main()
