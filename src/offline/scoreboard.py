"""Who won each rack, from the broadcast's scoreboard: the player whose score box changes.

The scoreboard is not read (no OCR): each player's score box is watched for a change. That works however the rack
ended (the last ball potted, waived, or conceded) and whoever broke (winner breaks or alternate breaks), and the
board may update late (after the next break): the change is looked for until the next rack ends.

    boxes: [(x1, y1, x2, y2), (x1, y1, x2, y2)]  player A's then player B's score digits, in image px
"""
import cv2
import numpy as np

STEP_S = 1.0  # seconds between sampled frames
SIDE = 10  # samples on each side of a moment; their median picture hides a replay or a graphic over the board
CHANGE = 8.0  # mean difference (0-255) of the digits' shape before and after a moment = the score changed
             # (a digit changing gives 13 to 36, a still board under 5)
HIDDEN_WINDOW = 30  # samples each side: a sample where both boxes differ from their median over this is the board
                    # hidden (a replay or a graphic), not a score change (that changes one box)
THUMB = (24, 24)


def parse_boxes(text: str) -> list:
    boxes = [tuple(int(v) for v in b.split(",")) for b in text.split()]
    if len(boxes) != 2 or any(len(b) != 4 for b in boxes):
        raise ValueError("need 2 boxes: 'x1,y1,x2,y2 x1,y1,x2,y2'")
    return boxes


def sample(video: str, boxes: list, keep=None) -> tuple:
    """(frame numbers, thumbnails per box [n, 24, 24] each), one sample every STEP_S seconds; only frames in `keep`
    (or next to one) when given: the main camera's frames, the ones a recording has (other cameras hide the board)."""
    cap = cv2.VideoCapture(video)
    step = max(1, round((cap.get(cv2.CAP_PROP_FPS) or 30.0) * STEP_S))
    frames, thumbs, n = [], [[] for _ in boxes], 0
    while cap.grab():
        n += 1
        if n % step or keep is not None and not ({n - 1, n, n + 1} & keep):
            continue
        ok, im = cap.retrieve()
        if not ok:
            break
        gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        frames.append(n)
        for k, (x1, y1, x2, y2) in enumerate(boxes):
            thumbs[k].append(_digits(gray[y1:y2, x1:x2]))
    cap.release()
    return frames, [np.array(t) for t in thumbs]


def _digits(box) -> np.ndarray:
    """The digits' shape: the box split into ink and background (Otsu). A see-through board lets people walking
    behind change its colors, not the shape of its digits; dark or light digits alike."""
    small = cv2.resize(box, THUMB, interpolation=cv2.INTER_AREA)
    _, ink = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return ink.astype(np.float32)


def changes(frames: list, thumbs: list) -> list:
    """[(frame, box index)] where a score box changes: the median picture of the SIDE samples before differs from
    that of the SIDE samples after; one event per change (the strongest moment of a run). Samples with the board
    hidden are left out first."""
    shown = _shown(thumbs)
    frames = [f for f, ok in zip(frames, shown) if ok]
    thumbs = [t[shown] for t in thumbs]
    events = []
    for k, t in enumerate(thumbs):
        diff = np.zeros(len(frames))
        for i in range(SIDE, len(frames) - SIDE + 1):
            before, after = np.median(t[i - SIDE:i], axis=0), np.median(t[i:i + SIDE], axis=0)
            diff[i] = float(np.mean(np.abs(before - after)))
        i = 0
        while i < len(frames):
            if diff[i] > CHANGE:
                j = i
                while j + 1 < len(frames) and diff[j + 1] > CHANGE:
                    j += 1
                peak = i + int(np.argmax(diff[i:j + 1]))
                events.append((frames[peak], k))
                i = j + 1
            else:
                i += 1
    return sorted(events)


def _shown(thumbs: list) -> np.ndarray:
    """Per sample, False where every box differs from its own median over the HIDDEN_WINDOW samples around."""
    n = len(thumbs[0])
    off = np.ones(n, bool)
    for t in thumbs:
        dev = np.array([np.mean(np.abs(t[i] - np.median(t[max(0, i - HIDDEN_WINDOW):i + HIDDEN_WINDOW + 1], axis=0)))
                        for i in range(n)])
        off &= dev > CHANGE
    return ~off


def rack_winners(racks: list, events: list) -> list:
    """Per rack, 0 (player A) or 1 (player B) or None. Each finished rack changes one score once, so the changes,
    in time order, go to the racks in order: each to the earliest rack still without a winner that had started,
    as long as the next rack has not ended yet (a board updating late, after the next break). Both boxes changing
    at once is unclear and ignored. None for a rack whose change is never seen (cut off by the end of the video)."""
    return assign(racks, events)[0]


def assign(racks: list, events: list) -> tuple:
    """(rack_winners(), [frames of score changes no rack takes]). A change no rack takes is a rack the analysis
    missed (its end merged into another rack, or not seen): the board's check on the racks found."""
    out, left = [None] * len(racks), []
    by_frame: dict = {}
    for f, b in events:
        by_frame.setdefault(f, set()).add(b)
    for f in sorted(by_frame):
        if len(by_frame[f]) != 1:
            continue
        for k, r in enumerate(racks):
            late = k + 1 < len(racks) and f > racks[k + 1]["end"]
            if out[k] is None and r["start"] < f and not late:
                out[k] = next(iter(by_frame[f]))
                break
        else:
            left.append(f)
    return out, left
