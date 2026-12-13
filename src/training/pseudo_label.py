"""Training images for YOLO from recorded clips (self-training): frames of the clips' videos, labelled with the
recording's own detections that are sure, or steady.

    python src/training/pseudo_label.py --out data/dataset_pseudo [--every 2]

Only clips with a truth file in groundtruth/ (the tuning and training clips) are used, never groundtruth/test/.
For every --every seconds of a clip, the frame gets
  * ball / cueball boxes the recording saw at confidence SURE or more, or at MIN_CONF or more if a box of the same
    label sits within STEADY_PX of it in at least STEADY_MIN of the STEADY_WINDOW recorded frames around it (a ball
    the detector sees only now and then, e.g. in a tight rack or a rail's shadow),
  * cue (stick) boxes the recording saw,
  * everything outside the table outline (plus MARGIN px) painted black: balls on other tables are not labelled,
    so they must not be shown as background; cue boxes there are dropped.
A frame is kept only when its ball and cueball boxes number exactly the balls the truth file has on the table then
(the balls left at the rack's end, plus those potted later), away from pots and breaks: a ball not labelled would
teach the detector that a ball is background.
Then data.yaml lists the original dataset's train images and these.
"""
import argparse
import glob
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from offline.score import load_record  # noqa: E402

CLASSES = {"ball": 0, "cue": 1, "cueball": 2}  # as data/dataset/data.yaml
SURE = 0.5
MIN_CONF = 0.15
STEADY_PX = 6.0
STEADY_WINDOW = 10  # recorded frames each side
STEADY_MIN = 6
MARGIN = 40
QUIET = 90  # video frames around a pot or a break left out


def _steady(frames: list, k: int, box: list) -> bool:
    cx, cy = (box[2] + box[4]) / 2, (box[3] + box[5]) / 2
    hits = 0
    for j in range(max(0, k - STEADY_WINDOW), min(len(frames), k + STEADY_WINDOW + 1)):
        if j == k:
            continue
        if any(b[6] == box[6] and np.hypot((b[2] + b[4]) / 2 - cx, (b[3] + b[5]) / 2 - cy) <= STEADY_PX
               for b in frames[j]["balls"]):
            hits += 1
    return hits >= STEADY_MIN


def on_table(truth: dict, f: int) -> int | None:
    """Balls on the table (cue ball too) at frame f, from the truth file; None near a pot, a break, or between racks."""
    for r in truth["racks"]:
        lo = (r["break"][1] + QUIET) if r["break"] else 0
        if "left" not in r or not lo <= f <= r["end"] - QUIET:
            continue
        if any(q["seen"] - QUIET <= f <= q["gone"] + QUIET for q in r["pots"]):
            return None
        return len(r["left"]) + sum(1 for q in r["pots"] if q["gone"] > f)
    return None


def label_clip(video: str, header: dict, frames: list, every: float, out: str, name: str, truth: dict) -> int:
    cap = cv2.VideoCapture(video)
    fps = header.get("fps") or cap.get(cv2.CAP_PROP_FPS)
    poly = np.array(header["corners"], np.float32)
    center = poly.mean(axis=0)
    grown = (center + (poly - center) * (1 + MARGIN / max(1.0, float(np.ptp(poly, axis=0).max())))).astype(np.int32)
    by_f = {fr["f"]: k for k, fr in enumerate(frames)}
    step = max(1, round(every * fps))
    made = 0
    for f in sorted(by_f):
        if (f - frames[0]["f"]) % step >= 2:  # (recordings keep every 2nd frame)
            continue
        k = by_f[f]
        want = on_table(truth, f)
        if want is None:
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, f - 1)
        ok, img = cap.read()
        if not ok:
            continue
        h, w = img.shape[:2]
        mask = np.zeros((h, w), np.uint8)
        cv2.fillPoly(mask, [grown], 255)
        img[mask == 0] = 0
        rows = []
        for b in frames[k]["balls"] + frames[k].get("edge", []):
            if b[7] >= SURE or b[7] >= MIN_CONF and _steady(frames, k, b):
                rows.append((CLASSES[b[6]], b[2], b[3], b[4], b[5]))
        if sum(1 for r in rows if r[0] != CLASSES["cue"]) != want:
            continue
        for x1, y1, x2, y2 in frames[k].get("sticks", []):
            if mask[min(h - 1, (y1 + y2) // 2), min(w - 1, (x1 + x2) // 2)]:
                rows.append((CLASSES["cue"], x1, y1, x2, y2))
        stem = f"{name}_{f:06d}"
        cv2.imwrite(os.path.join(out, "images", stem + ".jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        with open(os.path.join(out, "labels", stem + ".txt"), "w") as fh:
            for c, x1, y1, x2, y2 in rows:
                fh.write(f"{c} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}\n")
        made += 1
    return made


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("--out", default=os.path.join("data", "dataset_pseudo"))
    a.add_argument("--every", type=float, default=2.0)
    args = a.parse_args()
    for d in ("images", "labels"):
        os.makedirs(os.path.join(args.out, d), exist_ok=True)
    total = 0
    for p in sorted(glob.glob(os.path.join("groundtruth", "*.json"))):  # not groundtruth/test
        name = os.path.splitext(os.path.basename(p))[0]
        rec = os.path.join("outputs", "records", name + ".jsonl")
        video = os.path.join("data", "raw", name + ".mp4")
        if not (os.path.exists(rec) and os.path.exists(video)):
            print("skip", name, "(no recording or video)")
            continue
        header, frames = load_record(rec)
        with open(p, encoding="utf-8") as fh:
            truth = json.load(fh)
        n = label_clip(video, header, frames, args.every, args.out, name, truth)
        total += n
        print(name, n, "images")
    base = os.path.abspath(os.path.join("data", "dataset"))
    with open(os.path.join(args.out, "data.yaml"), "w", encoding="utf-8") as fh:
        fh.write(f"train:\n  - {os.path.join(base, 'train', 'images')}\n  - {os.path.abspath(os.path.join(args.out, 'images'))}\n"
                 f"val: {os.path.join(base, 'valid', 'images')}\nnc: 3\nnames: ['ball', 'cue', 'cueball']\n")
    print(total, "images in", args.out)


if __name__ == "__main__":
    main()
