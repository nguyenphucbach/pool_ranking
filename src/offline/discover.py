"""Find videos to analyze: search YouTube, keep long pool matches filmed by one fixed camera, queue them.

    python src/offline/discover.py                       # the built-in searches
    python src/offline/discover.py --query "giải bida lỗ phân hạng" --per-query 30
    python src/offline/discover.py --per-channel 0       # the searches only, not the good channels' videos
    python src/offline/discover.py --urls-file facebook_links.txt --cookies-from-browser firefox
                                                         # given links (Facebook videos): checked by frames only

Each video found is checked once and saved in the `videos` table of the stats database (see store.py), so a run
skips what earlier runs saw. Besides the searches, the latest videos of each channel that gave GOOD_CHANNEL analyzed
matches of players who are not professionals are looked at. The checks, cheapest first:
  1. Title and length: a pool match (not carom, snooker, a highlight reel or a national or international event's)
     between two players it names, at least MIN_MINUTES long.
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
    "pool 9 bi trực tiếp vs",
    "pool 10 bi trực tiếp vs",
    "bida lỗ chấp hạng trực tiếp",
    "giải pool 9 bi hạng E F G",
    "giải pool 9 bi hạng H I K",
    "kèo pool 9 bi chạm",
    "full trận pool 9 bi",
    "full trận pool 10 bi",
    "giải pool 9 bi mở rộng trực tiếp",
    "giải pool phong trào hạng trực tiếp",
    "giải bida lỗ hạng F G H trực tiếp",
    "giải bida lỗ hạng I K trực tiếp",
    "giải pool nội bộ câu lạc bộ hạng",
    # the top ranks (A-E) were the fewest found (2026-12-17: 8 ranked players of A-E against 87 of F-I)
    "giải pool 9 bi hạng A B trực tiếp",
    "giải pool 10 bi hạng A B trực tiếp",
    "pool 9 bi hạng B trực tiếp",
    "giải bida lỗ hạng C D E trực tiếp",
    "giải pool hạng D E trực tiếp",
    "giải bida lỗ chấp hạng A B C",
]
GOOD_CHANNEL = 2  # analyzed videos a channel needs before its other videos are looked at
PER_CHANNEL = 60  # latest videos (and as many past streams) looked at per good channel
POOL_WORDS = ["pool", "9 bi", "10 bi", "9-ball", "9 ball", "10-ball", "10 ball", "bida lo", "bi-a lo", "bi a lo",
              "phan hang", "chap hang"]  # rank tournaments: carom ones say so, and the frames need pool balls
RANK = re.compile(r"\(\s*([A-IK][+-]?)\s*\)")  # a player's rank after the name: "Nguyễn A (C)", "Trần B ( H+)"
# ranks a title gives the whole match or tournament: "hạng E,F", "HẠNG E - F", "OPEN F-G-H-I", "D - E - F"
LEVEL = re.compile(r"\bhang\s+([a-ik](?:\s*[-,/&]\s*[a-ik]|\s+va\s+[a-ik])*)\b|\b([a-ik](?:\s*-\s*[a-ik])+)\b")
NATIONAL = ["vo dich quoc gia", "vdqg", "vo dich qg", "quoc gia viet nam", "dai hoi the thao toan quoc"]
# national and international events: their players have no rank A-K, and broadcasts of them are many (a title that
# gives ranks is never one)
PRO = NATIONAL + ["dai hoi the thao", "dai hoi tdtt", "national sports game", "sea games", "seagames", "world", "wpa", "asian",
                  "universal", "golden nine", "duya", "matchroom", "mosconi", "us open", "pro tour"]
NOT_POOL = ["carom", "3 bang", "ba bang", "1 bang", "libre", "snooker", "highlight", "#shorts", "tong hop",
            "top 10", "huong dan", "tutorial"]
MIN_MINUTES = 20
SAMPLES = 6  # frames, spread over 10%..90% of the video
SAME_PX = 25  # gray levels: a pixel this close in two frames did not change
FIXED_SHARE = 0.7  # median share of unchanged pixels between frames: one fixed camera (broadcasts: ~0.3-0.45)
MIN_BALLS = 6  # pool balls seen in at least one frame (carom: 3-6 seen, as balls are over-counted; every analyzed pool match: 6+)
OUT = "outputs/discover"


def unstyle(text: str) -> str:
    """NFKC, with a space where styled letters change style: "𝐇𝐀̣𝐍𝐆 𝐅-𝐆-𝐇𝗖𝗛𝗨𝗡𝗚" (bold, then sans bold) is
    "HẠNG F-G-H CHUNG", not "HẠNG F-G-HCHUNG"."""
    out, last = [], None
    for c in text:
        o = ord(c)
        style = (o - 0x1D400) // 52 if 0x1D400 <= o < 0x1D6A4 else None
        if style is not None and last is not None and style != last:
            out.append(" ")
        if style is not None or not unicodedata.combining(c):
            last = style
        out.append(c)
    return unicodedata.normalize("NFKC", "".join(out))


def title_of(info: dict) -> str:
    """A video's title from yt-dlp's metadata. A Facebook video's is "Facebook Live" (or none): its post's text says
    the players, their ranks and the event, so its first two lines are the title then."""
    title = info.get("title") or ""
    if plain(title).strip() in ("", "facebook live", "video"):
        lines = [ln.strip() for ln in (info.get("description") or "").splitlines() if ln.strip()]
        title = " | ".join(lines[:2]) or title
    return title


def plain(text: str) -> str:
    """Lowercase without Vietnamese accents or styled letters: "Bi-a Lỗ" -> "bi-a lo", "𝐏𝐎𝐎𝐥 𝟗" -> "pool 9"."""
    text = unicodedata.normalize("NFD", unstyle(text).lower()).replace("đ", "d")
    return "".join(c for c in text if unicodedata.category(c) != "Mn")


def title_check(title: str, seconds: float | None, pool_channel: bool = False) -> str | None:
    """None if the title and length fit a pool match, else why not. A channel whose pool matches were analyzed
    (pool_channel) often leaves "pool" out ("LIVE 🔴 A vs B | R1 🏆 ..."): the frames' balls tell carom apart."""
    t = plain(title or "")
    bad = next((w for w in NOT_POOL if w in t), None)
    if bad:
        return f"title says {bad!r}"
    if professional(title):
        return "professional players (no rank A-K)"
    if not pool_channel and not any(w in t for w in POOL_WORDS) and not title_ranks(title):
        return "title does not say pool"
    if re.search(r"\w\s+\+\s+\w|\w\+\w", t):
        return "two players a side"  # "Dũng Moi + Văn Sinh vs Mạnh Te + Huy": no one player's numbers
    from offline.board import title_players  # board reads this module's patterns: imported when needed
    if not title_players(title):
        # a table's whole day ("(BÀN 4) GIẢI POOL 9 BI ..."): 50-90 racks of many players, hours to analyze and no
        # one's numbers; only 1 of 11 such crawled videos had the names on its scoreboard
        return "no two players named"
    if not seconds or seconds < MIN_MINUTES * 60:
        return f"shorter than {MIN_MINUTES} min"
    return None


def title_ranks(title: str) -> list:
    """Ranks written after the players' names in the title, in order: "A (G) - B (H)" -> ["G", "H"]."""
    return RANK.findall(unicodedata.normalize("NFKC", title or "").upper())


def title_level(title: str) -> list:
    """The ranks a title gives the whole match or tournament, in its order: "Giải nội bộ hạng E,F" -> ["E", "F"],
    "9 - BALL OPEN F-G-H-I" -> ["F", "G", "H", "I"]; ["QG"] for a national championship (its best players);
    [] when it says none."""
    t = plain(title or "")
    m = LEVEL.search(t)
    if m:
        return [c.upper() for c in re.findall(r"\b[a-ik]\b", m.group(1) or m.group(2))]
    return ["QG"] if any(w in t for w in NATIONAL) else []


def professional(title: str) -> bool:
    """A national or international event's match, whose players have no rank A-K."""
    level = title_level(title)
    return not title_ranks(title) and (level == ["QG"] or not level and any(w in plain(title or "") for w in PRO))


def stillness(frames: list) -> float:
    """Median share of pixels that stay the same between consecutive frames (small gray copies)."""
    g = [cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (96, 54), interpolation=cv2.INTER_AREA).astype(int)
         for f in frames]
    return float(np.median([np.mean(np.abs(a - b) < SAME_PX) for a, b in zip(g, g[1:])])) if len(g) > 1 else 0.0


# YouTube's JS challenges are solved with node when it is there (yt-dlp only looks for deno by itself)
JS = {"js_runtimes": {"node": {}}} if shutil.which("node") else {}


def search(query: str, n: int) -> list:
    """[{"id", "url", "title", "channel", "duration"}] for the first n YouTube results (metadata only)."""
    import yt_dlp
    with yt_dlp.YoutubeDL({"quiet": True, "skip_download": True, "extract_flat": True, **JS}) as y:
        res = y.extract_info(f"ytsearch{n}:{query}", download=False)
    return [{"id": e["id"], "url": f"https://www.youtube.com/watch?v={e['id']}", "title": e.get("title") or "",
             "channel": e.get("channel") or e.get("uploader"), "duration": e.get("duration")}
            for e in res.get("entries") or [] if e and e.get("id")]


def channel_videos(video_url: str, n: int) -> list:
    """Like search(): the latest n videos and n past streams of the channel that put up this video."""
    import yt_dlp
    with yt_dlp.YoutubeDL({"quiet": True, "skip_download": True, **JS}) as y:
        channel = y.extract_info(video_url, download=False, process=False).get("channel_url")
    if not channel:
        return []
    out = []
    with yt_dlp.YoutubeDL({"quiet": True, "skip_download": True, "extract_flat": True, "playlistend": n,
                           "ignoreerrors": True, **JS}) as y:
        for tab in ("videos", "streams"):
            res = y.extract_info(f"{channel}/{tab}", download=False) or {}
            out += [{"id": e["id"], "url": f"https://www.youtube.com/watch?v={e['id']}", "title": e.get("title") or "",
                     "channel": res.get("channel") or res.get("uploader"), "duration": e.get("duration")}
                    for e in res.get("entries") or [] if e and e.get("id")]
    return out


def from_url(url: str, browser: str | None = None) -> dict:
    """Like search()'s rows, for one video page of any site yt-dlp reads (a Facebook video, a YouTube one): its
    metadata only. With a browser ("firefox"), its signed-in cookies are sent (Facebook shows many videos only then)."""
    import yt_dlp
    with yt_dlp.YoutubeDL({"quiet": True, "skip_download": True, **_cookies(browser), **JS}) as y:
        e = y.extract_info(url, download=False)
    return {"id": e["id"], "url": e.get("webpage_url") or url, "title": title_of(e),
            "channel": e.get("channel") or e.get("uploader"), "duration": e.get("duration")}


def _cookies(browser: str | None) -> dict:
    return {"cookiesfrombrowser": (browser,)} if browser else {}


def sample_frames(url: str, seconds: float, n: int = SAMPLES, browser: str | None = None) -> list:
    """n frames at 10%..90% of the video, read from the stream (480p) by ffmpeg."""
    import yt_dlp
    with yt_dlp.YoutubeDL({"quiet": True, "skip_download": True, **_cookies(browser),
                           "format": "bv*[height<=480][ext=mp4]/bv*[height<=480]/bv*/b[height<=480]/b", **JS}) as y:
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


def check(video: dict, detector, browser: str | None = None) -> dict:
    """Fill "status" ("candidate" or "rejected"), "reason", "stillness", "balls"; saves the frames of a candidate.
    A video the user gave ("given": a link pasted in, often a Facebook post whose title is its text) is judged by
    its length and frames only."""
    video.update(status="rejected", stillness=None, balls=None, ranks=",".join(title_ranks(video["title"])) or None)
    if video.get("given"):
        short = not video["duration"] or video["duration"] < MIN_MINUTES * 60
        video["reason"] = f"shorter than {MIN_MINUTES} min" if short else None
    else:
        video["reason"] = title_check(video["title"], video["duration"], video.get("pool_channel", False))
    if video["reason"]:
        return video
    frames = sample_frames(video["url"], video["duration"], browser=browser)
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
    a = argparse.ArgumentParser(description="Search YouTube (or check given links, e.g. Facebook videos) for "
                                            "fixed-camera pool matches and queue them")
    a.add_argument("--query", action="append", help="search text (repeat for several); default: the built-in list")
    a.add_argument("--per-query", type=int, default=20)
    a.add_argument("--per-channel", type=int, default=PER_CHANNEL, help="videos looked at per good channel (0: none)")
    a.add_argument("--db", default="data/stats.db")
    a.add_argument("--url", action="append", help="a video page to check and queue (Facebook, YouTube, ...): "
                   "repeat for several; only these are looked at")
    a.add_argument("--urls-file", help="a text file of video pages, one per line (# starts a comment)")
    a.add_argument("--cookies-from-browser", metavar="BROWSER", help="read the pages with this browser's cookies")
    args = a.parse_args()
    from detection.yolo_detector import YOLODetector

    os.makedirs(os.path.dirname(args.db) or ".", exist_ok=True)
    db = store.connect(args.db)
    seen = store.known_videos(db)
    detector = None
    found = 0
    given = list(args.url or [])
    if args.urls_file:
        with open(args.urls_file, encoding="utf-8") as f:
            given += [ln.split("#")[0].strip() for ln in f if ln.split("#")[0].strip()]
    if given:
        sources = [(f"link: {u}", lambda u=u: [dict(from_url(u, args.cookies_from_browser), given=True)]) for u in given]
    else:
        sources = [(q, lambda q=q: search(q, args.per_query)) for q in args.query or QUERIES]
    if args.per_channel and not args.query and not given:
        amateur = {}  # channel: (url, analyzed matches of ranked or unknown players); a pro channel's are not looked at
        for c, u, t in db.execute("SELECT channel, url, title FROM videos WHERE status = 'analyzed' "
                                  "AND channel IS NOT NULL ORDER BY url"):
            if not professional(t):
                amateur[c] = (amateur.get(c, (u, 0))[0], amateur.get(c, (u, 0))[1] + 1)
        good = [(c, u) for c, (u, n) in amateur.items() if n >= GOOD_CHANNEL]
        sources += [(f"channel: {c}", lambda u=u: channel_videos(u, args.per_channel)) for c, u in good]
    for q, find in sources:
        if q.startswith("link: ") and re.findall(r"\d+", q) and re.findall(r"\d+", q)[-1] in seen:
            continue  # a Facebook link looked at on an earlier night (its id is its last number): not read again
        try:
            listed = find()
        except Exception as e:  # a search or channel YouTube refuses must not stop the rest
            print(f"skipped {q}: {e.__class__.__name__}")
            continue
        for v in listed:
            if v["id"] in seen:
                continue
            seen.add(v["id"])
            v["pool_channel"] = q.startswith("channel: ")
            if (v.get("given") or title_check(v["title"], v["duration"], v["pool_channel"]) is None) \
                    and detector is None:
                detector = YOLODetector()
            v["query"] = q
            try:
                check(v, detector, args.cookies_from_browser)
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
