"""Read the broadcast's scoreboard: where the two scores are, and the players' names beside them (OCR).

    found = board.find("data/raw/pool.mp4")  # {"race_to": 20, "boxes": [(x1, y1, x2, y2), ...], "names": [a, b]}

Boards differ from one stream to the next (two rows at the bottom left, a panel at the top right, a strip across the
bottom), but all say "RACE TO n". The board is looked for around that text: the scores are two digit boxes of the
same size, in a column or a row, seen in most samples, never above n, and changing rarely (a shot clock changes all
the time); the names are the steady lettered text nearest each score. Player A is the top (or left) score, as in
the ground truth. The boxes then give each rack's winner (scoreboard.py); the names read are close, but an accent
or a letter may be wrong.
"""
import difflib
import re
import unicodedata

import cv2
import numpy as np

from offline.discover import RANK, plain, unstyle

RACE = re.compile(r"(?:[RA]ACE\s*T[O0]|CH[ẠA]M)\s*(\d+)?", re.I)  # "CHẠM 6": race to 6 on Vietnamese boards
FULL = 5  # whole frames read to find "RACE TO"
CROP = 20  # frames whose board area is read for scores and names
DOWN = 0.15  # share of a score's reads (in time order) that may be lower than the one before (misreads)
STEADY = 0.4  # share of the CROP frames a score or a name is read in
ROOM = 0.2  # share of a score box's height added on its left and right
ZOOM = 2  # the board area is enlarged this much before reading: single digits are missed at screen size
AREA = (0.25, 0.2)  # the board area: this share of the frame's width and height on each side of "RACE TO"
LIKE = 0.45  # how alike (0-1) a title's names and the board's must be on average to tell which is A
NOT_NAME = {  # words of a title that are not a player's name (accents left out)
    "giai", "pool", "ball", "balls", "billiards", "billiard", "bida", "bi-a", "vong", "bang", "last", "chung", "ket",
    "final", "live", "truc", "tiep", "cup", "open", "race", "cham", "chap", "part", "game", "full", "match", "sieu",
    "kinh", "keo", "tv", "idol"}  # not "bi" (Bí The), "tai", "tran", "so", "dien", "hang", "thu", "lan": names too
GAME = re.compile(r"(?<!\d)\d+\s*-?\s*(?:bi|balls?)\b", re.I)  # "9 BI", "10-ball", "SẾU10 BALL": cut out
STAGE = re.compile(r"\b(?:tứ|bán|chung)\s+kết\b", re.I)  # "TỨ KẾT" after a name is no part of it
#              (boards shorten names: "JARSON" for Jerson Cumayas, "D.Q.HOÀNG" for Dương Quốc Hoàng)
_readers: dict = {}


def _reader(langs: tuple):
    if langs not in _readers:
        import easyocr  # slow to import, and only needed here
        _readers[langs] = easyocr.Reader(list(langs), gpu=True, verbose=False)
    return _readers[langs]


def _frames(video: str, n: int) -> list:
    """n frames spread over 5%..95% of the video."""
    cap = cv2.VideoCapture(video)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out = []
    for k in range(n):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(total * (0.05 + 0.9 * k / max(1, n - 1))))
        ok, im = cap.read()
        if ok:
            out.append(im)
    cap.release()
    return out


def _read(reader, im, x0=0, y0=0, z=1, **kw) -> list:
    """[{"box": (x1, y1, x2, y2) in frame px, "text", "conf"}]"""
    out = []
    for b, text, conf in reader.readtext(im, **kw):
        xs, ys = [p[0] for p in b], [p[1] for p in b]
        out.append({"box": (x0 + min(xs) / z, y0 + min(ys) / z, x0 + max(xs) / z, y0 + max(ys) / z),
                    "text": text, "conf": float(conf)})
    return out


def _center(b) -> tuple:
    return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2


def groups(dets: list, n: int) -> list:
    """Detections at the same place (centres within about a box height), kept when read in >= STEADY of n frames.
    Each detection has "f", its frame's index. -> [{"box", "dets"}]"""
    out = []
    for d in dets:
        (cx, cy), h = _center(d["box"]), d["box"][3] - d["box"][1]
        for g in out:
            (gx, gy), gh = _center(g["box"]), g["box"][3] - g["box"][1]
            if abs(cx - gx) < 0.8 * max(h, gh) and abs(cy - gy) < 0.5 * max(h, gh):
                g["dets"].append(d)
                break
        else:
            out.append({"box": d["box"], "dets": [d]})
    return [g for g in out if len({d["f"] for d in g["dets"]}) >= STEADY * n]


def split_score(det: dict) -> tuple:
    """A name read together with its score ("HUY C300 1") -> (name det, score det), the score's box the text's
    right end; else (det, None)."""
    m = re.match(r"^(.*[^\d\s].*?)\s+(\d{1,2})$", det["text"])
    if not m or RACE.search(det["text"]):
        return det, None
    b = det["box"]
    w = (b[2] - b[0]) * len(m.group(2)) / len(det["text"])
    return dict(det, text=m.group(1).strip()), dict(det, text=m.group(2), box=(b[2] - w, b[1], b[2], b[3]))


def score_pair(digit_groups: list, race_to: int | None) -> list | None:
    """The two score boxes [A, B] among groups of digit reads: never above race_to, going down in at most DOWN of
    the reads (or once: a misread; a shot clock goes down all the time, a score only rises, though in a long match
    it rises in most samples), the same height, lined up in a column (A on top) or a row (A on the left); the pair
    read most."""
    def seen(g):
        return len({d["f"] for d in g["dets"]})

    cands = []
    for g in digit_groups:
        vals = [int(d["text"]) for d in sorted(g["dets"], key=lambda d: d["f"])]
        if race_to and max(vals) > race_to:
            continue
        if sum(b < a for a, b in zip(vals, vals[1:])) > max(1, DOWN * len(vals)):
            continue  # a shot clock
        cands.append(g)
    best = None
    for i, a in enumerate(cands):
        for b in cands[i + 1:]:
            ha, hb = a["box"][3] - a["box"][1], b["box"][3] - b["box"][1]
            if not 0.67 < ha / hb < 1.5:
                continue
            (ax, ay), (bx, by) = _center(a["box"]), _center(b["box"])
            column, row = abs(ax - bx) < ha, abs(ay - by) < 0.5 * ha
            if not (column or row):
                continue
            if best is None or seen(a) + seen(b) > best[0]:
                first = (ay < by) if column else (ax < bx)
                best = (seen(a) + seen(b), [a, b] if first else [b, a])
    return best[1] if best else None


def box_of(g: dict) -> tuple:
    """A score group's box in frame px: the median read, widened to 0.6 of its height when thinner (a "1"), with
    ROOM on each side (a "1" with its flag cut by the box's edge changes shape when the picture moves a pixel).
    No room above or below: past the board's edge the scene shows through, and people walking by would look like
    a score change."""
    b = np.median(np.array([d["box"] for d in g["dets"]]), axis=0)
    h = b[3] - b[1]
    grow = max(0.0, 0.6 * h - (b[2] - b[0])) / 2 + ROOM * h
    return tuple(int(round(v)) for v in (b[0] - grow, b[1], b[2] + grow, b[3]))


def names_near(boxes: list, name_groups: list) -> list:
    """Per score box, the most read text of the nearest name group in line with it (sharing its rows or its columns:
    a name beside its score, or on a banner above or below it), each group used once; None when there is none (a
    sponsor's logo under the board can be nearer than the name at the far end of its strip)."""
    def in_line(g, b):
        x1, y1, x2, y2 = g["box"]
        return min(y2, b[3]) > max(y1, b[1]) or min(x2, b[2]) > max(x1, b[0])

    left, out = list(name_groups), []
    for b in boxes:
        line = [g for g in left if in_line(g, b)]
        if not line:
            out.append(None)
            continue
        g = min(line, key=lambda g: np.hypot(*np.subtract(_center(g["box"]), _center(b))))
        left.remove(g)
        texts = [d["text"] for d in g["dets"]]
        out.append(max(set(texts), key=texts.count))
    return out


def find(video: str) -> dict | None:
    """{"race_to", "boxes": [A, B] or None, "names": [A, B], "ranks": [A, B] (when the board shows them)}; None when
    no "RACE TO" is read."""
    return read(_frames(video, FULL), _frames(video, CROP))


def read(full: list, crops: list) -> dict | None:
    """find() on frames: "RACE TO" looked for in `full`, the scores and names read in `crops` (spread over the
    match, so the scores change in some)."""
    vi, digits_only = _reader(("vi", "en")), _reader(("en",))
    if not full or not crops:
        return None
    H, W = full[0].shape[:2]
    races = [(d["box"], m.group(1)) for im in full for d in _read(vi, im) if (m := RACE.search(d["text"]))]
    if not races:
        return None
    numbers = [v for _, v in races if v]
    race_to = int(max(set(numbers), key=numbers.count)) if numbers else None
    cx, cy = _center(np.median(np.array([b for b, _ in races]), axis=0))
    x0, x1 = int(max(0, cx - AREA[0] * W)), int(min(W, cx + AREA[0] * W))
    y0, y1 = int(max(0, cy - AREA[1] * H)), int(min(H, cy + AREA[1] * H))
    digits, names = [], []
    for f, im in enumerate(crops):
        big = cv2.resize(im[y0:y1, x0:x1], None, fx=ZOOM, fy=ZOOM, interpolation=cv2.INTER_CUBIC)
        for d in _read(digits_only, big, x0, y0, ZOOM, allowlist="0123456789", text_threshold=0.5, low_text=0.3):
            if d["conf"] > 0.5 and len(d["text"]) <= 2:
                digits.append(dict(d, f=f))
        for d in _read(vi, big, x0, y0, ZOOM):
            if d["conf"] > 0.3 and not RACE.search(d["text"]):
                name, score = split_score(dict(d, f=f))
                if score:
                    digits.append(score)
                if sum(c.isalpha() for c in name["text"]) >= 3:
                    names.append(name)
    pair = score_pair(groups(digits, len(crops)), race_to)
    if not pair:
        return {"race_to": race_to, "boxes": None, "names": [None, None], "ranks": [None, None]}
    boxes = [box_of(g) for g in pair]
    named = [split_rank(n) for n in names_near(boxes, groups(names, len(crops)))]
    return {"race_to": race_to, "boxes": boxes, "names": [n for n, _ in named], "ranks": [r for _, r in named]}


def split_rank(name: str | None) -> tuple:
    """A board name may carry its player's rank: "NGUYỄN HOÀNG (G)" -> ("NGUYỄN HOÀNG", "G"); else (name, None)."""
    m = re.match(r"^(.*?)\s*" + RANK.pattern + r"\s*$", name or "", re.I)
    return (m.group(1), m.group(2).upper()) if m and m.group(1) else (name, None)


def scores_at(cap, boxes: list, frame: int, fps: float) -> list:
    """[A's score, B's score] read (digits only) at a few frames just before `frame`, each the read most of them
    agree on; None for a box not read (the board hidden)."""
    out = []
    for x1, y1, x2, y2 in boxes:
        h, reads = y2 - y1, []
        for back in (4, 2, 0):  # seconds before: a passer-by or a replay rarely covers them all
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(frame - back * fps)))
            ok, im = cap.read()
            if not ok:
                continue
            crop = im[max(0, y1 - h // 2):y2 + h // 2, max(0, x1 - h):x2 + h]
            big = cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
            reads += [t for _, t, c in _reader(("en",)).readtext(big, allowlist="0123456789") if c > 0.4 and len(t) <= 2]
        top = max(set(reads), key=reads.count) if reads else None
        out.append(int(top) if top is not None and reads.count(top) >= 2 else None)
    return out


def point(before: list, after: list) -> int | None:
    """0 (A) or 1 (B) when exactly that score went up by one, else None (the board shown or hidden, a misread)."""
    if None in before or None in after:
        return None
    up = [k for k in (0, 1) if after[k] == before[k] + 1 and after[1 - k] == before[1 - k]]
    return up[0] if up else None


def real_points(video: str, boxes: list, frames: list, gap_s: float = 20.0) -> list:
    """The frames among `frames` (score changes) where the scores read gap_s before and after show a point."""
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    out = [f for f in frames if point(scores_at(cap, boxes, f - gap_s * fps, fps),
                                      scores_at(cap, boxes, f + gap_s * fps, fps)) is not None]
    cap.release()
    return out


def _name_in(part: str, last: bool) -> tuple:
    """(name, rank) in one side of "A vs B": the run of words nearest the "vs" (the last run of the left side, the
    first of the right) that has no word of the event ("pool", "giải", "race"...), a rank "(G)" taken out and any
    other bracket ("(BN)") dropped; (None, None) when no name is left."""
    m = RANK.search(part)
    rank = m.group(1).upper() if m else None
    part = re.sub(r"\([^)]*\)|\[[^]]*\]|['\"].*?['\"]", " ", part).split("(")[0]  # "SUCAL(7,9,10)": cut
    runs, run = [], []
    for w in part.split():
        if plain(w).strip(".:!") in NOT_NAME or not re.search(r"\w", w):
            runs, run = runs + [run], []
        else:
            run.append(w)
    runs = [r for r in runs + [run] if r and any(re.search(r"[^\W\d_]", w) for w in r)]
    if not runs:
        return None, None
    words = runs[-1 if last else 0]
    return " ".join(words), rank


def title_players(title: str) -> list | None:
    """[(name, rank), (name, rank)] of the two players a title names, in its order: "NGUYỄN HOÀNG (G) - KHOA
    NGUYỄN (H), GIẢI...", "[S4] BẢNG C | PHẠM NGUYÊN VS THÀNH NHÂN | ...", "CHUNG KẾT | HỒ SỞ PHÁT - CHU VIỆT
    HOÀNG | ..."; None when no part of it reads as two names."""
    text = STAGE.sub("|", GAME.sub("|", unstyle(title or "")))
    text = re.sub(r"\bsố\s*\d+\b", "|", text, flags=re.I)  # "Bình Mỹ Đình số 7": a match's number, not the name
    parts = [p for p in re.split(r"[|,★🏆]|(?<!\d):|:(?!\d)", text) if p.strip()]
    if any(re.search(r"\w\s*\+\s*\w", p) for p in parts):
        return None  # "A + B vs C + D": two players a side
    # "vs" first: "9 - BALL" is not two names, and "A vs B chấp 6" is a handicap; "A chấp B" before "-":
    # "Trận chiến cuối cùng - Việt Ái chấp số Bình Mỹ Đình"; "A đại chiến B", "A đấu B" last
    for sep in (r"\s+v(?:s|\.|s\.)?\s+", r"\s+(?:đi\s+)?chấp(?:\s+số)?\s+", r"\s+-\s+|(?<=\))\s*-\s*",
                r"\s+(?:đại\s+chiến|đấu)\s+"):
        for p in parts:
            sides = re.split(sep, p, flags=re.I)
            if len(sides) != 2:
                continue
            a, b = _name_in(sides[0], last=True), _name_in(sides[1], last=False)
            if a[0] and b[0]:
                return [a, b]
    return None


# "A (đi) chấp B số 7", "(BRYANT CHẤP SỐ 5,7,9,10)", "X vs Y chấp 6"; "chạm 6 - chấp 1" is a game on the wire
HANDICAP = re.compile(r"ch[ấa]p\s+(?:[^|,()\d:]+?\s+)?s[ốo]\s*(\d+(?:\s*,\s*\d+)*)|ch[ấa]p\s+(\d+)\b", re.I)
SPOT_BALLS = 5  # "chấp 1".."chấp 4" with no "số": games given on the wire, not a ball


def title_handicap(title: str) -> dict | None:
    """{"giver", "balls"} of a ball handicap in the title: the stronger player, who must pot the game ball as usual
    (None when the title does not say which one), and the balls that win a rack for the other one: [7] for "chấp số
    7" (the 7, then the 8, potted as the lowest ball), [5, 7, 9, 10] when the title lists them. None if no handicap."""
    text = unicodedata.normalize("NFKC", title or "")
    for m in HANDICAP.finditer(text):
        balls = [int(b) for b in re.findall(r"\d+", m.group(1) or m.group(2))]
        if m.group(2) and balls[0] < SPOT_BALLS:
            continue
        before = re.split(r"[|:(★,]", text[:m.start()])[-1]
        before = re.sub(r"\s+đi\s*$", " ", before, flags=re.I)
        two = re.search(r"\s(?:vs?\.?|-)\s", before, re.I)
        return {"giver": None if two else _name_in(before, last=True)[0], "balls": balls}
    return None


def rank_gap(balls: list, game_ball: int) -> int:
    """About how many ranks a handicap spans (one ball a rank): the balls below the game ball that win for the
    weaker player: 2 for [7] in 9-ball (the 7 and the 8), 3 for [5, 7, 9, 10] in 10-ball."""
    if len(balls) == 1:
        return max(0, game_ball - balls[0])
    return sum(1 for b in balls if b < game_ball)


def handicap_side(giver: str | None, names: list) -> str | None:
    """"A" or "B": which of the match's players the giver is, when the names tell; else None."""
    if not giver or not all(names):
        return None
    a, b = _like(giver, names[0]), _like(giver, names[1])
    if max(a, b) >= 2 * LIKE and abs(a - b) >= 0.2:
        return "A" if a > b else "B"
    return None


def _like(a: str, b: str) -> float:
    """How alike two names are (0-1), accents and case left out; a board name that is part of the title's
    ("Duy" in "Tấn Duy") counts as alike."""
    a, b = plain(a).strip(), plain(b).strip()
    if a and b and (f" {a} " in f" {b} " or f" {b} " in f" {a} "):
        return 0.9
    return difflib.SequenceMatcher(None, a, b).ratio()


def from_title(title: str, names: list) -> tuple:
    """(names, ranks, ordered) of A and B. A title's names are full and spelled by hand, so they replace the
    board's, in the board's order (A: the top or left score) when the board's names tell which is which. When they
    do not (no board, or the board read a logo or a slogan), the title's order is kept and ordered is False: it is
    the board's order in most matches (13 of 15 crawled). Without two names in the title: the board's names, no
    ranks."""
    found = title_players(title)
    if not found:
        return list(names), [None, None], True
    (ta, ra), (tb, rb) = found
    if all(names):
        same = _like(ta, names[0]) + _like(tb, names[1])
        swapped = _like(ta, names[1]) + _like(tb, names[0])
        if abs(same - swapped) >= 0.2 and max(same, swapped) >= 2 * LIKE:
            return ([ta, tb], [ra, rb], True) if same > swapped else ([tb, ta], [rb, ra], True)
    return [ta, tb], [ra, rb], False
