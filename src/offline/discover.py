"""Find videos to analyze: search YouTube, keep long pool matches filmed by one fixed camera, queue them.

    python src/offline/discover.py                       # the built-in searches
    python src/offline/discover.py --query "giải bida lỗ phân hạng" --per-query 30

Each video found is checked once and saved in the `videos` table of the stats database (see store.py), so a run
skips what earlier runs saw. The checks, cheapest first:
  1. Title and length: a pool match (not carom, snooker or a highlight reel), at least MIN_MINUTES long.
  2. Frames: SAMPLES frames sampled across the video (streamed, nothing downloaded). One fixed camera keeps most
     of the picture the same between them; a broadcast cuts between cameras. The ball detector must see pool
     balls on a table in some of them.
Passing videos are "candidate"; the sampled frames are kept in outputs/discover/<id>/ (to read names and ranks off
the scoreboard later, or to look at).
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import unicodedata

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from offline import store  # noqa: E402

QUERIES = [
    "giải bida lỗ phân hạng",
    "giải pool 9 bi phân hạng",
    "giải pool 10 bi phân hạng",
    "giải bida 9 bi chấp hạng",
    "giải bida 10 bi chấp hạng",
    "pool 9 bi hạng C trực tiếp",
    "pool 10 bi hạng D trực tiếp",
    "giải billiards pool câu lạc bộ trực tiếp",
]
POOL_WORDS = ["pool", "9 bi", "10 bi", "9-ball", "9 ball", "10-ball", "10 ball", "bida lo", "bi-a lo", "bi a lo",
              "phan hang", "chap hang"]  # rank tournaments: carom ones say so, and the frames need pool balls
RANK = re.compile(r"\(([A-IK][+-]?)\)")  # a player's rank after the name: "Nguyễn A (C)", "Trần B (H+)"
NOT_POOL = ["carom", "3 bang", "ba bang", "1 bang", "libre", "snooker", "highlight", "#shorts", "tong hop",
            "top 10", "huong dan", "tutorial"]
MIN_MINUTES = 20
SAMPLES = 6  # frames, spread over 10%..90% of the video
SAME_PX = 25  # gray levels: a pixel this close in two frames did not change
FIXED_SHARE = 0.7  # median share of unchanged pixels between frames: one fixed camera (broadcasts: ~0.3-0.45)
MIN_BALLS = 4  # pool balls seen in at least one frame (a carom table has 3-4, a talking head none)
OUT = "outputs/discover"


def plain(text: str) -> str:
    """Lowercase without Vietnamese accents or styled letters: "Bi-a Lỗ" -> "bi-a lo", "𝐏𝐎𝐎𝐥 𝟗" -> "pool 9"."""
    text = unicodedata.normalize("NFD", unicodedata.normalize("NFKC", text).lower()).replace("đ", "d")
    return "".join(c for c in text if unicodedata.category(c) != "Mn")


def title_check(title: str, seconds: float | None) -> str | None:
    """None if the title and length fit a pool match, else why not."""
    t = plain(title or "")
    bad = next((w for w in NOT_POOL if w in t), None)
    if bad:
        return f"title says {bad!r}"
    if not any(w in t for w in POOL_WORDS) and not title_ranks(title):
        return "title does not say pool"
    if not seconds or seconds < MIN_MINUTES * 60:
        return f"shorter than {MIN_MINUTES} min"
    return None


def title_ranks(title: str) -> list:
    """Ranks written after the players' names in the title, in order: "A (G) - B (H)" -> ["G", "H"]."""
    return RANK.findall(unicodedata.normalize("NFKC", title or "").upper())


def stillness(frames: list) -> float:
    """Median share of pixels that stay the same between consecutive frames (small gray copies)."""
    g = [cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (96, 54), interpolation=cv2.INTER_AREA).astype(int)
         for f in frames]
    return float(np.median([np.mean(np.abs(a - b) < SAME_PX) for a, b in zip(g, g[1:])])) if len(g) > 1 else 0.0


def search(query: str, n: int) -> list:
    """[{"id", "url", "title", "channel", "duration"}] for the first n YouTube results (metadata only)."""
    import yt_dlp
    with yt_dlp.YoutubeDL({"quiet": True, "skip_download": True, "extract_flat": True}) as y:
        res = y.extract_info(f"ytsearch{n}:{query}", download=False)
    return [{"id": e["id"], "url": f"https://www.youtube.com/watch?v={e['id']}", "title": e.get("title") or "",
             "channel": e.get("channel") or e.get("uploader"), "duration": e.get("duration")}
            for e in res.get("entries") or [] if e and e.get("id")]


def sample_frames(url: str, seconds: float, n: int = SAMPLES) -> list:
    """n frames at 10%..90% of the video, read from the stream (480p) by ffmpeg."""
    import yt_dlp
    with yt_dlp.YoutubeDL({"quiet": True, "skip_download": True,
                           "format": "bv*[height<=480][ext=mp4]/bv*[height<=480]/bv*"}) as y:
        stream = y.extract_info(url, download=False)["url"]
    ffmpeg = shutil.which("ffmpeg")
    out = []
    for k in range(n):
        t = seconds * (0.1 + 0.8 * k / max(1, n - 1))
        p = subprocess.run([ffmpeg, "-v", "error", "-ss", f"{t:.0f}", "-i", stream, "-frames:v", "1",
                            "-f", "image2pipe", "-vcodec", "png", "-"], capture_output=True, timeout=120)
        im = cv2.imdecode(np.frombuffer(p.stdout, np.uint8), cv2.IMREAD_COLOR) if p.stdout else None
        if im is not None:
            out.append(im)
    return out


def most_balls(frames: list, detector) -> int:
    return max((sum(1 for d in dets if d[6] in ("ball", "cueball")) for dets in detector.detect_batch(frames)),
               default=0)


def check(video: dict, detector) -> dict:
    """Fill "status" ("candidate" or "rejected"), "reason", "stillness", "balls"; saves the frames of a candidate."""
    video.update(status="rejected", stillness=None, balls=None, ranks=",".join(title_ranks(video["title"])) or None)
    video["reason"] = title_check(video["title"], video["duration"])
    if video["reason"]:
        return video
    frames = sample_frames(video["url"], video["duration"])
    if len(frames) < 3:
        video["reason"] = "could not read frames"
        return video
    video["stillness"] = round(stillness(frames), 2)
    if video["stillness"] < FIXED_SHARE:
        video["reason"] = f"camera moves or cuts (stillness {video['stillness']})"
        return video
    video["balls"] = most_balls(frames, detector)
    if video["balls"] < MIN_BALLS:
        video["reason"] = f"only {video['balls']} balls seen"
        return video
    video.update(status="candidate", reason=None)
    folder = os.path.join(OUT, video["id"])
    os.makedirs(folder, exist_ok=True)
    for k, f in enumerate(frames):
        cv2.imwrite(os.path.join(folder, f"{k}.jpg"), f)
    return video


def main() -> None:
    a = argparse.ArgumentParser(description="Search YouTube for fixed-camera pool matches and queue them")
    a.add_argument("--query", action="append", help="search text (repeat for several); default: the built-in list")
    a.add_argument("--per-query", type=int, default=20)
    a.add_argument("--db", default="data/stats.db")
    args = a.parse_args()
    from detection.yolo_detector import YOLODetector

    os.makedirs(os.path.dirname(args.db) or ".", exist_ok=True)
    db = store.connect(args.db)
    seen = store.known_videos(db)
    detector = None
    found = 0
    for q in args.query or QUERIES:
        for v in search(q, args.per_query):
            if v["id"] in seen:
                continue
            seen.add(v["id"])
            if title_check(v["title"], v["duration"]) is None and detector is None:
                detector = YOLODetector()
            v["query"] = q
            try:
                check(v, detector)
            except Exception as e:  # a private, removed or unreadable video must not stop the search
                v.update(status="rejected", reason=f"error: {e.__class__.__name__}")
            store.save_video(db, v)
            found += v["status"] == "candidate"
            print(f"{v['status']:9} {v['id']} {v.get('ranks') or '-':6} {(v['reason'] or '')[:36]:36} "
                  f"{v['title'][:60]}")
    db.close()
    print(f"{found} new candidates; saved to {args.db}")


if __name__ == "__main__":
    main()
