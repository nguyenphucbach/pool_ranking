"""Find the 4 corners of the table's playing surface in a fixed-camera video, without clicking.

    corners = find_corners(sample_frames("data/raw/pool.mp4"))   # [(x, y)] top-left, top-right, bottom-right, bottom-left

Steps: the median of a few frames (players move, the table does not); the cloth colour (the most common colour in
the middle of the picture); the cloth-coloured region holding the middle; a straight line fitted to each of its 4
sides; each side then moved inward to where the cloth becomes solid, because a rail of the same colour as the cloth
joins it in the region but has gaps (sights, highlights, shadows). The lines cross at the cloth's corners; the
far side is then moved out by FAR_EDGE (in table space, so perspective is kept), where balls in its pockets show.
"""
import cv2
import numpy as np

TOL = 22  # Lab distance (lightness counts half) from the cloth colour that is still cloth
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


def cloth_mask(picture: np.ndarray) -> np.ndarray:
    """255 where the picture has the cloth's colour and is joined to the middle of the picture, else 0."""
    h, w = picture.shape[:2]
    lab = cv2.cvtColor(cv2.GaussianBlur(picture, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    mid = lab[h // 3: 2 * h // 3, w // 3: 2 * w // 3].reshape(-1, 3)
    q = (mid // 8).astype(int)
    key = q[:, 0] * 10000 + q[:, 1] * 100 + q[:, 2]
    keys, counts = np.unique(key, return_counts=True)
    cloth = np.median(mid[key == keys[np.argmax(counts)]], axis=0)
    d = np.sqrt((0.5 * (lab[..., 0] - cloth[0])) ** 2 + (lab[..., 1] - cloth[1]) ** 2 + (lab[..., 2] - cloth[2]) ** 2)
    mask = cv2.morphologyEx((d < TOL).astype(np.uint8) * 255, cv2.MORPH_CLOSE, np.ones((CLOSE, CLOSE), np.uint8))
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
    """[(x, y)] of the table: top-left, top-right, bottom-right, bottom-left (image px, rounded)."""
    picture = np.median(np.stack(frames), axis=0).astype(np.uint8)
    mask = cloth_mask(picture)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    pts = max(cnts, key=cv2.contourArea).reshape(-1, 2).astype(float)
    hull = cv2.convexHull(pts.astype(np.float32)).reshape(-1, 2)
    rough = [hull[np.argmin(hull.sum(1))], hull[np.argmax(hull[:, 0] - hull[:, 1])],
             hull[np.argmax(hull.sum(1))], hull[np.argmin(hull[:, 0] - hull[:, 1])]]
    lines = [_side_line(pts, a, b) for a, b in zip(rough, rough[1:] + rough[:1])]
    cloth = np.float32(order(_crossings(_move_to_solid(lines, mask))))
    H = cv2.getPerspectiveTransform(np.float32([[0, 0], [1000, 0], [1000, 500], [0, 500]]), cloth)
    e = FAR_EDGE
    out = cv2.perspectiveTransform(np.float32([[[0, -e], [1000, -e], [1000, 500], [0, 500]]]), H)[0]
    return [(int(round(x)), int(round(y))) for x, y in out]


def plausible(corners: list, shape: tuple) -> bool:
    """Whether found corners can be the table: the share of the picture (shape: height, width) they cover."""
    share = cv2.contourArea(np.float32(corners)) / (shape[0] * shape[1])
    return AREA[0] <= share <= AREA[1]


def draw(frame: np.ndarray, corners: list) -> np.ndarray:
    """A copy of the frame with the found table outlined, to check by eye."""
    im = frame.copy()
    cv2.polylines(im, [np.array(corners, np.int32)], True, (0, 0, 255), 2)
    for k, (x, y) in enumerate(corners):
        cv2.circle(im, (x, y), 6, (0, 255, 255), -1)
        cv2.putText(im, str(k + 1), (x + 8, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    return im
