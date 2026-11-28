"""One night's run: find new videos (discover.py), then analyze queued ones until morning (crawl.py --until).

    python src/offline/nightly.py                   # stop starting new videos at 07:00
    python src/offline/nightly.py --until 06:30

Meant to be started every night by Windows Task Scheduler (see README). The machine is kept awake while it runs.
Everything it prints goes to outputs/logs/nightly/<date>.log as well.
"""
import argparse
import datetime
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from offline.crawl import keep_awake  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
LOGS = os.path.join("outputs", "logs", "nightly")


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
    a.add_argument("--until", default="07:00", help="HH:MM: start no new video after this time")
    a.add_argument("--per-query", type=int, default=20, help="search results looked at per search")
    a.add_argument("--db", default="data/stats.db")
    a.add_argument("--cookies-from-browser", metavar="BROWSER", help="download with this browser's cookies (firefox)")
    args = a.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    os.chdir(os.path.dirname(os.path.dirname(HERE)))  # the project folder, whoever started this
    keep_awake()
    os.makedirs(LOGS, exist_ok=True)
    with open(os.path.join(LOGS, f"{datetime.date.today()}.log"), "a", encoding="utf-8") as log:
        py = sys.executable
        step([py, os.path.join(HERE, "discover.py"), "--per-query", str(args.per_query), "--db", args.db], log)
        cookies = ["--cookies-from-browser", args.cookies_from_browser] if args.cookies_from_browser else []
        step([py, os.path.join(HERE, "crawl.py"), "--until", args.until, "--db", args.db] + cookies, log)
        log.write(f"=== {datetime.datetime.now():%Y-%m-%d %H:%M} done\n")


if __name__ == "__main__":
    main()
