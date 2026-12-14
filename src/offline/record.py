"""Pass 1: run the pipeline over a whole video, headless, and save what each processed frame saw.

    python src/offline/record.py --video data/raw/pool.mp4 --corners "479,285 867,280 1031,626 249,618"

Output (JSON lines): a header {"video", "corners", "view", "stride", "fps", "frame_count"}, then one line per
processed frame (f = 1-based frame number in the video, as read):
    balls:  [tx, ty, x1, y1, x2, y2, label, conf, L, a, b]  filtered detections, table px + image box + LAB color
    edge:   same, for balls dropped only for being within the margin of the table edge (pocket jaws, rails)
    tracks: [id, tx, ty, label]                             tracker output
    sticks: [x1, y1, x2, y2]                                cue stick boxes
    shot:   1 while a shot is running
    on_table, potted, seen: the live (online) count
    events: log lines ([POCKET], [RECOUNT], [NEW RACK], ...)
    people: [x1, y1, x2, y2, conf, L, a, b]                 people (players, referee, crowd) with their shirt's LAB,
                                                            on every PERSON_EVERY-th line only
Frames from another camera (a broadcast cutting to an overhead view) or a graphic are skipped: no line.
"""
import argparse
import contextlib
import io
import json
import os
import sys

import cv2
import numpy as np
from ultralytics import YOLO

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.pipeline import Pipeline  # noqa: E402
from game.identity import ball_color  # noqa: E402
from game.labels import is_cue_stick  # noqa: E402

BATCH = 8  # processed frames per YOLO call
PERSON_MODEL = "yolov8n.pt"  # COCO model: class 0 is a person
PERSON_CONF = 0.3
PERSON_EVERY = 4  # people are looked for on every 4th processed frame (they move far slower than balls)
VIEW_SAMPLES = 60  # frames spread over the video; their median picture is the main camera's view
VIEW_PIXEL = 25  # gray levels: a thumbnail pixel this close to the main view matches it
VIEW_MATCH = 0.6  # a frame matching less of the main view is another camera or a graphic, and is skipped


def parse_corners(text: str) -> list:
    pts = [tuple(int(v) for v in p.split(",")) for p in text.split()]
    if len(pts) != 4:
        raise ValueError("need 4 corners: 'x,y x,y x,y x,y'")
    return pts


def _ball(frame, det, pos) -> list:
    x1, y1, x2, y2, _cx, _cy, label, conf = det
    c = ball_color(frame, (x1, y1, x2, y2))
    lab = [round(float(v), 1) for v in c] if c is not None else [None, None, None]
    return [round(pos[0], 1), round(pos[1], 1), int(x1), int(y1), int(x2), int(y2), label, round(float(conf), 3), *lab]


def _person(frame, box, conf) -> list:
    """A person's box and shirt color: the median LAB of the upper body (the middle half across, from a fifth to
    half way down the box), where a player's shirt is whether they stand, sit or bend over the table."""
    x1, y1, x2, y2 = (int(v) for v in box)
    w, h = x2 - x1, y2 - y1
    torso = frame[y1 + h // 5:y1 + h // 2, x1 + w // 4:x2 - w // 4]
    lab = [None, None, None]
    if torso.size:
        lab = [round(float(v), 1) for v in np.median(cv2.cvtColor(torso, cv2.COLOR_BGR2LAB).reshape(-1, 3), axis=0)]
    return [x1, y1, x2, y2, round(float(conf), 3), *lab]


def _edge_balls(p, dets) -> list:
    """Ball detections the pipeline drops only for being within its margin of the table edge (a ball hanging in a
    pocket jaw, or on the rail): (det, table position)."""
    out = []
    m, w, h = p.table_margin, p.mapper.DST_W, p.mapper.DST_H
    for det in dets:
        x1, y1, x2, y2, cx, cy, label, conf = det
        if is_cue_stick(label) or conf < p.detection_min_confidence:
            continue
        if not (p.detection_box_min <= x2 - x1 <= p.detection_box_max and p.detection_box_min <= y2 - y1 <= p.detection_box_max):
            continue
        mx, my = p.mapper.map_point(float(cx), float(cy))
        inside = m <= mx <= w - m and m <= my <= h - m
        if not inside and -m <= mx <= w + m and -m <= my <= h + m:
            out.append((det, (mx, my)))
    return out


def _thumb(frame) -> np.ndarray:
    return cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (64, 36), interpolation=cv2.INTER_AREA).astype(np.int16)


def view_match(thumb: np.ndarray, ref: np.ndarray) -> float:
    """Fraction of a frame's thumbnail that looks like the main camera's view. A player in front hides part of
    it (0.8 and up); another camera (overhead, close-up) or a graphic shares little (under 0.5)."""
    return float(np.mean(np.abs(thumb - ref) < VIEW_PIXEL))


def main_view(cap) -> np.ndarray:
    """The main camera's view: the median thumbnail of frames spread over the video (it is on most of the time)."""
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    thumbs = []
    for i in np.linspace(0, max(0, n - 2), VIEW_SAMPLES).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, frame = cap.read()
        if ok:
            thumbs.append(_thumb(frame))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    return np.median(thumbs, axis=0)


def record(video: str, corners: list, out: str, view: str = "end", stride: int = 2, model=None,
           max_frames: int | None = None) -> int:
    """Returns the number of frames written. (Every 4th frame of a 60 fps video was tried: twice as fast, but a
    rack's end was found late and 3 of its pots missed on one training clip.)"""
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    p = Pipeline(fps=fps, model_path=model, view=view, log_path=os.path.join("outputs", "logs", "record_detections.csv"))
    p.draw = False  # nobody looks: drawing the overlay is wasted time
    with contextlib.redirect_stdout(io.StringIO()):
        for x, y in corners:
            p.mouse_callback(cv2.EVENT_LBUTTONDOWN, x, y)

    seen = {}
    split = p._split_detections

    def spy(dets):
        r = split(dets)
        seen["raw"] = dets
        seen["balls"], seen["positions"], seen["sticks"] = r
        return r

    p._split_detections = spy
    track = p.tracker.update

    def spy_track(*a, **k):
        seen["tracks"] = track(*a, **k)
        return seen["tracks"]

    p.tracker.update = spy_track
    # YOLO runs on BATCH frames at once; the pipeline then takes each frame's detections in turn
    detect_batch, pending = p.detector.detect_batch, []
    p.detector.detect = lambda frame: pending.pop(0)
    people = YOLO(PERSON_MODEL)
    ref, skipped = main_view(cap), 0
    written = 0
    with open(out, "w", encoding="utf-8") as f:
        f.write(json.dumps({"video": os.path.basename(video), "corners": corners, "view": view, "stride": stride,
                            "fps": fps, "frame_count": total}) + "\n")
        n, ended = 0, False
        while not ended:
            batch = []  # (frame number, frame)
            while len(batch) < BATCH and (max_frames is None or n < max_frames):
                if (n + 1) % stride:
                    ok, frame = cap.grab(), None  # skipped frame: not decoded into an image
                else:
                    ok, frame = cap.read()
                if not ok:
                    break
                n += 1
                if frame is None:
                    continue
                if view_match(_thumb(frame), ref) < VIEW_MATCH:
                    skipped += 1  # another camera or a graphic: the corners do not apply, record nothing
                else:
                    batch.append((n, frame))
            ended = len(batch) < BATCH
            if batch:
                pending[:] = detect_batch([frame for _, frame in batch])
                look = [k for k in range(len(batch)) if (written + k) % PERSON_EVERY == 0]
                found = dict(zip(look, people.predict([batch[k][1] for k in look], classes=[0], conf=PERSON_CONF,
                                                      device=p.detector.device, verbose=False))) if look else {}
            for k, (fn, frame) in enumerate(batch):
                r = found.get(k)
                persons = None if r is None else [_person(frame, b, c) for b, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist())]
                written += _record_frame(f, p, seen, fn, frame, persons)
                if total and written % 500 == 0:
                    print(f"  {fn}/{total} frames", flush=True)
    p.close()
    cap.release()
    if skipped:
        print(f"  skipped {skipped} processed frames not from the main camera")
    return written


def _record_frame(f, p, seen: dict, n: int, frame, persons: list | None) -> int:
    """Run the pipeline on one frame and write what it saw. Returns 1."""
    seen.clear()
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        p.process_frame(frame)
    balls = [_ball(frame, det, pos) for det, pos in zip(seen.get("balls", []), seen.get("positions", []))]
    edge = [_ball(frame, det, pos) for det, pos in _edge_balls(p, seen.get("raw", []))]
    tracks = [[int(t), round(float(x), 1), round(float(y), 1), lab] for t, x, y, lab in seen.get("tracks", [])]
    f.write(json.dumps({
        "f": n, "balls": balls, "edge": edge, "tracks": tracks,
        "sticks": [[int(v) for v in s] for s in seen.get("sticks", [])],
        "shot": int(p.shot.active),
        "on_table": p.count.on_table(len(p.pots.potted)), "potted": p.count.potted(len(p.pots.potted)),
        "seen": p.count.seen,
        "events": [ln for ln in log.getvalue().splitlines() if ln and not ln.startswith("[OCCLUDE]")],
        **({"people": persons} if persons is not None else {}),
    }) + "\n")
    return 1


def main() -> None:
    a = argparse.ArgumentParser(description="Record pipeline data for offline analysis")
    a.add_argument("--video", required=True)
    a.add_argument("--corners", required=True, help="4 table corners in image px: 'x,y x,y x,y x,y'")
    a.add_argument("--out", help="output .jsonl (default outputs/records/<video>.jsonl)")
    a.add_argument("--view", choices=("end", "side"), default="end")
    a.add_argument("--stride", type=int, default=2)
    a.add_argument("--model", default=None)
    a.add_argument("--max-frames", type=int, default=None)
    args = a.parse_args()
    out = args.out or os.path.join("outputs", "records", os.path.splitext(os.path.basename(args.video))[0] + ".jsonl")
    n = record(args.video, parse_corners(args.corners), out, args.view, args.stride, args.model, args.max_frames)
    print(f"wrote {n} frames to {out}")


if __name__ == "__main__":
    main()
