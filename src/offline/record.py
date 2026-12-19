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
import glob
import io
import json
import os
import sys

import cv2
import numpy as np
import torch
from ultralytics import YOLO

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_DLL_DIRS = []  # FFmpeg's DLL folders added for torchcodec (kept: closing one removes it)

from core.pipeline import Pipeline  # noqa: E402
from game.identity import ball_color  # noqa: E402
from game.labels import is_cue_stick  # noqa: E402

BATCH = 8  # processed frames per YOLO call
GPU_CHUNK = 16  # processed frames decoded on the GPU at once
PERSON_MODEL = "yolov8n.pt"  # COCO model: class 0 is a person
PERSON_CONF = 0.3
PERSON_EVERY = 4  # people are looked for on every 4th processed frame (they move far slower than balls)
VIEW_SAMPLES = 60  # frames spread over the video; their median picture is the main camera's view
VIEW_PIXEL = 25  # gray levels: a thumbnail pixel this close to the main view matches it
VIEW_MATCH = 0.6  # a frame matching less of the main view is another camera or a graphic, and is skipped
# A still table (players walking, aiming) is most of a match: then only every STILL_STRIDE-th video frame is processed
STILL_STRIDE = 8  # video frames
STILL_HOLD = 3.0  # seconds after the last motion on the table before thinning (a ball rolling slowly to a stop)
STILL_LAG = 8  # video frames between the two table thumbnails compared (a slow ball moves a pixel of the thumbnail)
STILL_WIDTH = 128  # px: the table thumbnail's width
STILL_PIXEL = 20  # gray levels: a thumbnail pixel changing more than this ...
STILL_COUNT = 3  # ... on this many pixels = something moved on the table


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


def table_area(corners: list) -> tuple:
    """The table's box in image px (x1, y1, x2, y2) and, at thumbnail size, which of its pixels are cloth (inside
    the corners): players walking around the table move the box but not the cloth."""
    xs, ys = [max(0, x) for x, _ in corners], [max(0, y) for _, y in corners]
    x1, y1, x2, y2 = min(xs), min(ys), max(xs) + 1, max(ys) + 1
    mask = np.zeros((y2 - y1, x2 - x1), np.uint8)
    cv2.fillPoly(mask, [np.array([(x - x1, y - y1) for x, y in zip(xs, ys)], np.int32)], 255)
    h = max(1, round((y2 - y1) * STILL_WIDTH / (x2 - x1)))
    return (x1, y1, x2, y2), cv2.resize(mask, (STILL_WIDTH, h), interpolation=cv2.INTER_AREA) == 255


def _table_thumb(frame, area: tuple) -> np.ndarray:
    (x1, y1, x2, y2), cloth = area
    crop = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    return cv2.resize(crop, cloth.shape[::-1], interpolation=cv2.INTER_AREA).astype(np.int16)


def moved(thumb: np.ndarray, before: np.ndarray, cloth: np.ndarray) -> bool:
    """Whether something moved on the cloth between two thumbnails of the table."""
    return int(np.count_nonzero((np.abs(thumb - before) > STILL_PIXEL) & cloth)) >= STILL_COUNT


def _gpu_decoder(video: str):
    """torchcodec's decoder on the GPU (NVDEC): decoding with OpenCV takes most of the CPU (48 s of CPU against 6 s
    for 6,000 frames of 720p), and with 4 videos at once the CPU is what runs hot. None without CUDA, torchcodec or
    its FFmpeg DLLs (tools/ffmpeg-*-shared*/bin), or for a video it cannot open: then OpenCV decodes on the CPU."""
    if not torch.cuda.is_available():
        return None
    try:
        for d in glob.glob(os.path.join(ROOT, "tools", "ffmpeg-*-shared*", "bin")):
            _DLL_DIRS.append(os.add_dll_directory(d))
        from torchcodec.decoders import VideoDecoder
        dec = VideoDecoder(video, device="cuda")
        return dec if dec.metadata.num_frames else None
    except Exception as e:  # noqa: BLE001 (any failure: decode on the CPU instead)
        print(f"  GPU decoding unavailable ({type(e).__name__}): decoding on the CPU")
        return None


def _bgr(batch) -> list:
    """torchcodec frames (N, RGB, H, W on the GPU) -> OpenCV images (H, W, BGR)."""
    return list(batch.flip(1).permute(0, 2, 3, 1).contiguous().cpu().numpy())


def _frames(cap, dec, stride: int, max_frames: int | None):
    """(frame number, image) of every stride-th frame, numbered from 1 as read, up to max_frames video frames."""
    limit = max_frames if max_frames is not None else float("inf")
    if dec is not None:
        end = int(min(limit, dec.metadata.num_frames))
        for s in range(stride - 1, end, GPU_CHUNK * stride):
            try:
                data = dec.get_frames_in_range(s, min(s + GPU_CHUNK * stride, end), stride).data
            except Exception as e:  # noqa: BLE001 (a broken stretch of the file: stop there, as OpenCV does)
                print(f"  decoding stopped at frame {s} ({type(e).__name__})")
                return
            for k, frame in enumerate(_bgr(data)):
                yield s + k * stride + 1, frame
        return
    n = 0
    while n < limit:
        if (n + 1) % stride:
            ok, frame = cap.grab(), None  # skipped frame: not decoded into an image
        else:
            ok, frame = cap.read()
        if not ok:
            return
        n += 1
        if frame is not None:
            yield n, frame


def main_view(cap, dec=None) -> np.ndarray:
    """The main camera's view: the median thumbnail of frames spread over the video (it is on most of the time)."""
    n = int(dec.metadata.num_frames if dec is not None else cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    at = [int(i) for i in np.linspace(0, max(0, n - 2), VIEW_SAMPLES).astype(int)]
    if dec is not None:
        return np.median([_thumb(f) for f in _bgr(dec.get_frames_at(at).data)], axis=0)
    thumbs = []
    for i in at:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, frame = cap.read()
        if ok:
            thumbs.append(_thumb(frame))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    return np.median(thumbs, axis=0)


def record(video: str, corners: list, out: str, view: str = "end", stride: int = 2, model=None,
           max_frames: int | None = None, check_at: float | None = None, stop_if=None) -> int:
    """Returns the number of frames written. Once check_at seconds of video are written, stop_if(path) is called
    once on the record so far (it may raise SystemExit to give the video up). (Every 4th frame of a 60 fps video was
    tried: twice as fast, but a rack's end was found late and 3 of its pots missed on one training clip.)"""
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
    dec = _gpu_decoder(video)
    ref, skipped = main_view(cap, dec), 0
    written, still = 0, 0
    area, recent = table_area(corners), []  # thumbnails of the table on the last STILL_LAG // stride read frames
    last_motion, last_kept = -STILL_HOLD * fps, -STILL_STRIDE
    part = out + ".part"  # renamed to out once complete: a recording cut off (the machine stopped) is never reused
    with open(part, "w", encoding="utf-8") as f:
        f.write(json.dumps({"video": os.path.basename(video), "corners": corners, "view": view, "stride": stride,
                            "fps": fps, "frame_count": total}) + "\n")
        frames, ended = _frames(cap, dec, stride, max_frames), False
        while not ended:
            batch = []  # (frame number, frame)
            for n, frame in frames:
                t = _table_thumb(frame, area)
                if len(recent) == max(1, STILL_LAG // stride):
                    if moved(t, recent.pop(0), area[1]):
                        last_motion = n
                recent.append(t)
                if n - last_motion > STILL_HOLD * fps and n - last_kept < STILL_STRIDE:
                    still += 1  # nothing has moved on the table for a while: a few frames of it are enough
                    continue
                last_kept = n
                if view_match(_thumb(frame), ref) < VIEW_MATCH:
                    skipped += 1  # another camera or a graphic: the corners do not apply, record nothing
                else:
                    batch.append((n, frame))
                    if len(batch) == BATCH:
                        break
            ended = len(batch) < BATCH
            if batch:
                pending[:] = detect_batch([frame for _, frame in batch])
                look = [k for k in range(len(batch)) if (written + k) % PERSON_EVERY == 0]
                found = dict(zip(look, people.predict([batch[k][1] for k in look], classes=[0], conf=PERSON_CONF,
                                                      device=p.detector.device, verbose=False,
                                                      quantize=16 if p.detector.device != "cpu" else None))) if look else {}
            for k, (fn, frame) in enumerate(batch):
                r = found.get(k)
                persons = None if r is None else [_person(frame, b, c) for b, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist())]
                written += _record_frame(f, p, seen, fn, frame, persons)
                if total and written % 500 == 0:
                    print(f"  {fn}/{total} frames", flush=True)
            if stop_if and check_at is not None and batch and batch[-1][0] >= check_at * fps:
                f.flush()
                stop_if(part)
                check_at = None
    os.replace(part, out)
    p.close()
    cap.release()
    if skipped:
        print(f"  skipped {skipped} processed frames not from the main camera")
    if still:
        print(f"  skipped {still} frames of a still table")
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
