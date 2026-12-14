"""Collect video links from Facebook pages: scroll each page's Videos tab and its Live tab in a browser signed in with
Firefox's Facebook cookies, and write the links not seen before into a links file for discover.py --urls-file.

    python src/offline/facebook.py                        # the pages in data/facebook_pages.txt
    python src/offline/facebook.py --page https://www.facebook.com/EmiBilliardsClub/ --scrolls 5

Facebook gives no way to search or list videos to programs, so a real browser reads the pages as a person would. It
goes slowly (PAUSE seconds between scrolls, a handful of pages a night) so the account is not taken for a bot. The
links found are added to data/facebook_links.txt (already known videos are left out by discover.py itself).
"""
import argparse
import os
import random
import re
import time

PAGES = os.path.join("data", "facebook_pages.txt")
LINKS = os.path.join("data", "facebook_links.txt")
SCROLLS = 8  # times each tab is scrolled to the bottom (each loads ~10 more videos)
PAUSE = (2.5, 5.0)  # seconds between scrolls, at random
TABS = ("videos", "live_videos")
# a reel is a clip of a minute or so, never a match: not taken
VIDEO = re.compile(r"facebook\.com/(?:[^/?#]+/videos/(?:[^/?#]+/)?\d+|watch/?\?v=\d+|watch/live/\?v=\d+)")


def read_list(path: str) -> list:
    """The lines of a list file, without # comments and blank lines."""
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [ln.split("#")[0].strip() for ln in f if ln.split("#")[0].strip()]


def video_links(hrefs: list) -> list:
    """The video pages among a page's links, each video once, in order, without tracking parameters."""
    out = {}
    for h in hrefs:
        m = VIDEO.search(h or "")
        if m:
            out.setdefault(video_id(m.group(0)), "https://www." + m.group(0))
    return list(out.values())


def video_id(url: str) -> str:
    """A Facebook video's number (yt-dlp's id for it)."""
    return re.findall(r"\d+", url)[-1]


def cookies() -> list:
    """Firefox's Facebook cookies, as Playwright takes them."""
    from yt_dlp.cookies import extract_cookies_from_browser
    return [{"name": c.name, "value": c.value, "domain": c.domain, "path": c.path or "/", "secure": bool(c.secure)}
            for c in extract_cookies_from_browser("firefox") if "facebook.com" in c.domain]


def collect(pages: list, scrolls: int) -> list:
    from playwright.sync_api import sync_playwright
    found = []
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(locale="vi-VN", viewport={"width": 1280, "height": 900})
        context.add_cookies(cookies())
        page = context.new_page()
        for base in pages:
            for tab in TABS:
                url = base.rstrip("/") + "/" + tab
                try:
                    page.goto(url, wait_until="domcontentloaded", timeout=60000)
                    time.sleep(random.uniform(*PAUSE))
                    for _ in range(scrolls):
                        page.mouse.wheel(0, 6000)
                        time.sleep(random.uniform(*PAUSE))
                    hrefs = page.eval_on_selector_all("a[href]", "els => els.map(e => e.href)")
                except Exception as e:  # a page that will not load must not stop the rest
                    print(f"skipped {url}: {e.__class__.__name__}")
                    continue
                links = video_links(hrefs)
                print(f"{len(links):3} videos  {url}", flush=True)
                found += [u for u in links if u not in found]
        browser.close()
    return found


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("--page", action="append", help="a Facebook page (repeat for several); default: " + PAGES)
    a.add_argument("--scrolls", type=int, default=SCROLLS)
    a.add_argument("--out", default=LINKS)
    args = a.parse_args()
    pages = args.page or read_list(PAGES)
    if not pages:
        raise SystemExit(f"no pages: list them in {PAGES}, one per line")
    known = set(read_list(args.out))
    new = [u for u in collect(pages, args.scrolls) if u not in known]
    with open(args.out, "a", encoding="utf-8") as f:
        f.writelines(u + "\n" for u in new)
    print(f"{len(new)} new video links added to {args.out}")


if __name__ == "__main__":
    main()
