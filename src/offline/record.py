"""Pass 1: run the pipeline over a whole video, headless, and save what each processed frame saw.

    python src/offline/record.py --video data/raw/pool.mp4 --corners "479,285 867,280 1031,626 249,618"

Output (JSON lines): a header {"video", "corners", "view", "stride", "fps", "frame_count"}, then one line per
processed frame (f = 1-based frame number in the video, as read):
    balls:  [tx, ty, x1, y1, x2, y2, label, conf, L, a, b]  filtered detections, table px + image box + LAB color
    tracks: [id, tx, ty, label]                             tracker output
    sticks: [x1, y1, x2, y2]                                cue stick boxes
    shot:   1 while a shot is running
    on_table, potted, seen: the live (online) count
    events: log lines ([POCKET], [RECOUNT], [NEW RACK], ...)
"""
import argparse
import contextlib
import io
import json
import os
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.pipeline import Pipeline  # noqa: E402
from game.identity import ball_color  # noqa: E402


def parse_corners(text: str) -> list:
    pts = [tuple(int(v) for v in p.split(",")) for p in text.split()]
    if len(pts) != 4:
        raise ValueError("need 4 corners: 'x,y x,y x,y x,y'")
    return pts


def record(video: str, corners: list, out: str, view: str = "end", stride: int = 2, model=None,
           max_frames: int | None = None) -> int:
    """Returns the number of frames written."""
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    p = Pipeline(fps=fps, model_path=model, view=view, log_path=os.path.join("outputs", "logs", "record_detections.csv"))
    with contextlib.redirect_stdout(io.StringIO()):
        for x, y in corners:
            p.mouse_callback(cv2.EVENT_LBUTTONDOWN, x, y)

    seen = {}
    split = p._split_detections

    def spy(dets):
        r = split(dets)
        seen["balls"], seen["positions"], seen["sticks"] = r
        return r

    p._split_detections = spy
    track = p.tracker.update

    def spy_track(*a, **k):
        seen["tracks"] = track(*a, **k)
        return seen["tracks"]

    p.tracker.update = spy_track
    written = 0
    with open(out, "w", encoding="utf-8") as f:
        f.write(json.dumps({"video": os.path.basename(video), "corners": corners, "view": view, "stride": stride,
                            "fps": fps, "frame_count": total}) + "\n")
        n = 0
        while max_frames is None or n < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            n += 1
            if n % stride:
                continue
            seen.clear()
            log = io.StringIO()
            with contextlib.redirect_stdout(log):
                p.process_frame(frame)
            balls = []
            for det, (tx, ty) in zip(seen.get("balls", []), seen.get("positions", [])):
                x1, y1, x2, y2, _cx, _cy, label, conf = det
                c = ball_color(frame, (x1, y1, x2, y2))
                lab = [round(float(v), 1) for v in c] if c is not None else [None, None, None]
                balls.append([round(tx, 1), round(ty, 1), int(x1), int(y1), int(x2), int(y2), label,
                              round(float(conf), 3), *lab])
            tracks = [[int(t), round(float(x), 1), round(float(y), 1), lab] for t, x, y, lab in seen.get("tracks", [])]
            f.write(json.dumps({
                "f": n, "balls": balls, "tracks": tracks,
                "sticks": [[int(v) for v in s] for s in seen.get("sticks", [])],
                "shot": int(p.shot.active),
                "on_table": p.count.on_table(len(p.pots.potted)), "potted": p.count.potted(len(p.pots.potted)),
                "seen": p.count.seen,
                "events": [ln for ln in log.getvalue().splitlines() if ln and not ln.startswith("[OCCLUDE]")],
            }) + "\n")
            written += 1
            if total and written % 500 == 0:
                print(f"  {n}/{total} frames", flush=True)
    p.close()
    cap.release()
    return written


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
