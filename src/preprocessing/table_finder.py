"""Find the 4 corners of the table's playing surface in a fixed-camera video, without clicking.

    corners = find_corners(sample_frames("data/raw/pool.mp4"))   # [(x, y)] top-left, top-right, bottom-right, bottom-left

Steps: the median of a few frames (players move, the table does not); the cloth colour (the most common colour in
the middle of the picture); the cloth-coloured region holding the middle; a straight line fitted to each of its 4
sides; each side then moved inward to where the cloth becomes solid, because a rail of the same colour as the cloth
joins it in the region but has gaps (sights, highlights, shadows). The lines cross at the cloth's corners; the
far side is then moved out by FAR_EDGE (in table space, so perspective is kept), where balls in its pockets show.
"""
import os

import cv2
import numpy as np

CORNER_MODEL = "models/table_corners.pt"  # the corner model, tried when the cloth colour finds no table
AGREE = 0.04  # share of the picture's width the cloth colour's and the corner model's corners may differ on average
TOL = 22  # Lab distance (lightness counts half) from the cloth colour that is still cloth
RETRY_TOLS = (32, 16)  # tried when TOL finds no plausible table: 32 for a cloth lit unevenly, whose bright middle
#                        alone is found at TOL; 16 for rails the colour of the cloth, which TOL takes in (a grey table)
#                        (14 and 45 were tried too, but outlined half a table or the floor on crawled videos)
CLOSE = 15  # px: holes this size in the cloth (balls, chalk marks) are filled
BAND = 3.0  # px: outline points this close to a side's line count for that line
SOLID = 0.9  # share of cloth along a line, from 15% to 85% of the side, that counts as solid cloth
HOLD = 12  # px: the cloth must stay solid this far inward
MOST = 0.15  # a side moves inward at most this share of its length
FAR_EDGE = 90  # table units (the surface is 1000 x 500) added beyond the far side: a ball in a far pocket jaw shows
#              there (the camera sees the far cushion's face, and a ball's centre is above the cloth; a low camera
#              needs the most: 45 lost far-cushion balls on pool_extract)
AREA = (0.08, 0.6)  # share of the picture a found table covers: 0.14-0.31 on the crawled videos; outside it the
#                     corners are wrong (the whole frame on a handheld video, a flat sliver on a close-up)
LEVEL = 0.3  # the near and far sides slope at most this (rise over run): a fixed camera is level
SPLAY = 0.08  # share of the near rail a near corner may lie inside the far one: nearer is wider, so the sides
# splay toward the camera (an outline narrowing toward it took in a wall, or another table)
FAR_SHARE = 0.2  # the far rail is at least this share of the near one (0.29 from a high camera at a table's end)
FLAT = 10  # the near rail is at most this many times the outline's height (wider is a line across the cloth)
SIDE_ASPECT = 3.2  # near rail this many times the outline's height: the long rails run across the picture (a
# side view). From behind a short rail the table looks 1-3 times as wide as deep; from its side, 4-8 times.
OUTSIDE = 0.25  # share of the picture's width / height a corner may lie beyond its edge (the far edge added above)


def sample_frames(video: str, n: int = 7) -> list:
    """n frames spread over 10%..90% of the video."""
    cap = cv2.VideoCapture(video)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out = []
    for k in range(n):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(total * (0.1 + 0.8 * k / (n - 1))))
        ok, im = cap.read()
        if ok:
            out.append(im)
    cap.release()
    return out


def cloth_mask(picture: np.ndarray, tol: float = TOL) -> np.ndarray:
    """255 where the picture has the cloth's colour and is joined to the middle of the picture, else 0."""
    h, w = picture.shape[:2]
    lab = cv2.cvtColor(cv2.GaussianBlur(picture, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    mid = lab[h // 3: 2 * h // 3, w // 3: 2 * w // 3].reshape(-1, 3)
    q = (mid // 8).astype(int)
    key = q[:, 0] * 10000 + q[:, 1] * 100 + q[:, 2]
    keys, counts = np.unique(key, return_counts=True)
    cloth = np.median(mid[key == keys[np.argmax(counts)]], axis=0)
    d = np.sqrt((0.5 * (lab[..., 0] - cloth[0])) ** 2 + (lab[..., 1] - cloth[1]) ** 2 + (lab[..., 2] - cloth[2]) ** 2)
    mask = cv2.morphologyEx((d < tol).astype(np.uint8) * 255, cv2.MORPH_CLOSE, np.ones((CLOSE, CLOSE), np.uint8))
    _, lbl, stats, _ = cv2.connectedComponentsWithStats(mask)
    c = lbl[h // 2, w // 2] or 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return (lbl == c).astype(np.uint8) * 255


def _side_line(pts: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple:
    """(point, direction) of the line through most outline points between corners a and b, away from the corners."""
    ab = b - a
    t = ((pts - a) @ ab) / (ab @ ab)
    off = np.abs((pts - a) @ (np.array([-ab[1], ab[0]]) / np.hypot(*ab)))
    mid = pts[(t > 0.1) & (t < 0.9) & (off < 0.08 * np.hypot(*ab) + 10)]
    best = None
    if len(mid) >= 2:
        rng = np.random.default_rng(0)
        for _ in range(300):  # RANSAC: the line through two points that most points lie close to
            i, j = rng.choice(len(mid), 2, replace=False)
            u = mid[j] - mid[i]
            if np.hypot(*u) < 0.2 * np.hypot(*ab):
                continue
            inl = np.abs((mid - mid[i]) @ (np.array([-u[1], u[0]]) / np.hypot(*u))) < BAND
            if best is None or inl.sum() > best.sum():
                best = inl
    side = mid[best] if best is not None and best.sum() >= 5 else np.array([a, b])
    vx, vy, x0, y0 = cv2.fitLine(side.astype(np.float32), cv2.DIST_L2, 0, 0.01, 0.01).ravel()
    return np.array([x0, y0]), np.array([vx, vy])


def _crossings(lines: list) -> list:
    """Corner k is where side k-1 meets side k."""
    out = []
    for (p1, d1), (p2, d2) in zip(lines[-1:] + lines[:-1], lines):
        out.append(p1 + np.linalg.solve(np.array([d1, -d2]).T, p2 - p1)[0] * d1)
    return out


def _move_to_solid(lines: list, mask: np.ndarray) -> list:
    """Move each side inward, parallel, to the first place where the cloth stays solid for HOLD px."""
    quad = _crossings(lines)
    center = np.mean(quad, axis=0)
    ts = np.linspace(0.15, 0.85, 200)[:, None]
    h, w = mask.shape
    out = []
    for k, (p0, d) in enumerate(lines):
        a, b = quad[k], quad[(k + 1) % 4]
        n = np.array([-d[1], d[0]])
        if (center - p0) @ n < 0:
            n = -n

        def share(o):
            p = (a + n * o) * (1 - ts) + (b + n * o) * ts
            x, y = p[:, 0].round().astype(int), p[:, 1].round().astype(int)
            ok = (x >= 0) & (y >= 0) & (x < w) & (y < h)
            return float((mask[y[ok], x[ok]] > 0).mean()) if ok.any() else 0.0

        most = int(MOST * np.hypot(*(b - a)))
        s = [share(o) for o in range(most + HOLD)]
        o = next((o for o in range(most) if min(s[o:o + HOLD]) >= SOLID), 0)
        out.append((p0 + n * o, d))
    return out


def order(points) -> list:
    """Top-left, top-right, bottom-right, bottom-left."""
    p = np.array(points, float)
    tl, br = p[np.argmin(p.sum(1))], p[np.argmax(p.sum(1))]
    rest = [x for x in p if not (np.array_equal(x, tl) or np.array_equal(x, br))]
    tr, bl = sorted(rest, key=lambda x: x[0] - x[1], reverse=True)
    return [tl, tr, br, bl]


def find_corners(frames: list) -> list:
    """[(x, y)] of the table: top-left, top-right, bottom-right, bottom-left (image px, rounded). The first plausible
    outline of TOL then RETRY_TOLS; the last one tried if none is."""
    picture = np.median(np.stack(frames), axis=0).astype(np.uint8)
    corners = [(0, 0)] * 4  # no outline at all: not plausible
    for poly in (False, True):  # the outline's extreme points, then (a bump on the outline taken for a corner)
        for tol in (TOL, *RETRY_TOLS):  # its four-sided simplification
            try:
                corners = _corners(cloth_mask(picture, tol), poly)
            except (ValueError, np.linalg.LinAlgError, cv2.error):  # no outline to fit lines to
                continue
            if plausible(corners, picture.shape):
                return corners
    return corners


def checked_corners(frames: list) -> list:
    """find_corners checked by the corner model: the cloth colour's outline when the model agrees with it (AGREE), the
    model's when they differ (the colour took a rail, a neighbouring table or a split screen), no outline ([(0, 0)] * 4,
    not plausible) when the model sees no table; find_corners alone when there are no weights."""
    corners = find_corners(frames)
    if not os.path.exists(CORNER_MODEL):
        return corners
    seen = model_corners(frames)
    if seen is None:
        return [(0, 0)] * 4
    apart = np.mean([np.hypot(a[0] - b[0], a[1] - b[1]) for a, b in zip(corners, seen)])
    return corners if apart <= AGREE * frames[0].shape[1] and plausible(corners, frames[0].shape) else seen


def model_corners(frames: list, weights: str = CORNER_MODEL) -> list | None:
    """[(x, y)] like find_corners, from the corner model (YOLO pose: the 4 corner pockets, clicked by hand on 244
    frames); None when it sees a table in under half the frames (a split screen, a close-up) or has no weights."""
    if not os.path.exists(weights):
        return None
    from ultralytics import YOLO
    seen = [r.keypoints.xy[0].cpu().numpy() for r in YOLO(weights).predict(frames, imgsz=640, conf=0.25, verbose=False)
            if len(r.boxes)]
    if len(seen) < (len(frames) + 1) // 2:
        return None
    return _extend(np.float32(np.median(np.stack(seen), axis=0)))  # already top-left, top-right, bottom-right, bottom-left


def _corners(mask: np.ndarray, poly: bool = False) -> list:
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    pts = max(cnts, key=cv2.contourArea).reshape(-1, 2).astype(float)
    hull = cv2.convexHull(pts.astype(np.float32)).reshape(-1, 2)
    rough = [hull[np.argmin(hull.sum(1))], hull[np.argmax(hull[:, 0] - hull[:, 1])],
             hull[np.argmax(hull.sum(1))], hull[np.argmin(hull[:, 0] - hull[:, 1])]]
    if poly:  # top two by height, then left to right (a wide near side puts its left corner lowest in x + y)
        four = sorted(_four_sides(hull), key=lambda q: q[1])
        (a, b), (c, d) = sorted(four[:2]), sorted(four[2:])
        rough = [np.array(a), np.array(b), np.array(d), np.array(c)]
    lines = [_side_line(pts, a, b) for a, b in zip(rough, rough[1:] + rough[:1])]
    return _extend(np.float32(order(_crossings(_move_to_solid(lines, mask)))))


def _extend(cloth: np.ndarray) -> list:
    """The cloth's corners (top-left, top-right, bottom-right, bottom-left) with the far side moved out by FAR_EDGE."""
    H = cv2.getPerspectiveTransform(np.float32([[0, 0], [1000, 0], [1000, 500], [0, 500]]), cloth)
    e = FAR_EDGE
    out = cv2.perspectiveTransform(np.float32([[[0, -e], [1000, -e], [1000, 500], [0, 500]]]), H)[0]
    return [(int(round(x)), int(round(y))) for x, y in out]


def _four_sides(hull: np.ndarray) -> list:
    """The hull simplified to four points (raising the tolerance until it has four)."""
    eps = 0.01 * cv2.arcLength(hull.reshape(-1, 1, 2), True)
    for _ in range(50):
        approx = cv2.approxPolyDP(hull.reshape(-1, 1, 2), eps, True).reshape(-1, 2)
        if len(approx) <= 4:
            break
        eps *= 1.2
    if len(approx) != 4:
        raise ValueError("no four-sided outline")
    return [tuple(map(float, p)) for p in approx]


def plausible(corners: list, shape: tuple) -> bool:
    """Whether found corners can be the table: the share of the picture (shape: height, width) they cover, an outline
    that does not cross itself, no corner far outside the picture, near and far sides about level (LEVEL), and the
    shape of a table (table_shaped)."""
    share = cv2.contourArea(np.float32(corners)) / (shape[0] * shape[1])
    h, w = shape[:2]
    inside = all(-OUTSIDE * w <= x <= (1 + OUTSIDE) * w and -OUTSIDE * h <= y <= (1 + OUTSIDE) * h for x, y in corners)
    (x0, y0), (x1, y1), (x2, y2), (x3, y3) = corners
    level = abs(y1 - y0) <= LEVEL * abs(x1 - x0) and abs(y2 - y3) <= LEVEL * abs(x2 - x3)
    return AREA[0] <= share <= AREA[1] and inside and level and bool(cv2.isContourConvex(np.int32(corners))) \
        and table_shaped(corners)


def table_shaped(corners: list) -> bool:
    """Whether the outline looks like a table seen from a fixed camera: its sides splay toward the camera (SPLAY),
    its far rail is not a sliver of the near one (FAR_SHARE), and it is not a flat line across the cloth (FLAT)."""
    p = sorted(corners, key=lambda c: c[1])
    (fl, fr), (nl, nr) = sorted(p[:2]), sorted(p[2:])
    near, far = nr[0] - nl[0], fr[0] - fl[0]
    height = (nl[1] + nr[1] - fl[1] - fr[1]) / 2
    return near > 0 and max(nl[0] - fl[0], fr[0] - nr[0]) <= SPLAY * near and far >= FAR_SHARE * near \
        and near <= FLAT * max(height, 1)


def guess_view(corners: list) -> str:
    """"side" when the long rails run across the picture (the near rail much wider than the table is deep), else
    "end" (the camera behind a short rail)."""
    p = sorted(corners, key=lambda c: c[1])
    near = abs(p[2][0] - p[3][0])
    height = (p[2][1] + p[3][1] - p[0][1] - p[1][1]) / 2
    return "side" if near > SIDE_ASPECT * max(height, 1) else "end"


def draw(frame: np.ndarray, corners: list) -> np.ndarray:
    """A copy of the frame with the found table outlined, to check by eye."""
    im = frame.copy()
    cv2.polylines(im, [np.array(corners, np.int32)], True, (0, 0, 255), 2)
    for k, (x, y) in enumerate(corners):
        cv2.circle(im, (x, y), 6, (0, 255, 255), -1)
        cv2.putText(im, str(k + 1), (x + 8, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    return im
