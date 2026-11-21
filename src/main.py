"""
Run the pool pipeline on a video.

    python src/main.py --video data/raw/pool.mp4

Click the 4 table corners in the first frame. Keys: space = pause, a/d or arrows = seek 5 s, q = quit.
Run from the project root (model and output paths are relative to it).
"""
import argparse
import os

import cv2

from core.pipeline import Pipeline
from detection.yolo_detector import DEFAULT_MODEL

WINDOW_TITLE = "Pool Video"
SEEK_SECONDS = 5.0
KEYS_LEFT = {81, 65361, 2424832}  # arrow-left codes across platforms (from waitKeyEx)
KEYS_RIGHT = {83, 65363, 2555904}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Pool ball detection and tracking")
    p.add_argument("--video", default=os.path.join("data", "raw", "pool.mp4"), help="input video path")
    p.add_argument("--model", default=str(DEFAULT_MODEL), help="YOLO weights (.pt)")
    p.add_argument("--stride", type=int, default=2, help="process 1 of every N frames")
    p.add_argument("--scale", type=float, default=0.8, help="display window scale")
    p.add_argument("--view", choices=("end", "side"), default="end",
                   help="camera position: end = behind a short rail (long rails go into the image), side = side view")
    return p.parse_args()


def seek(cap: cv2.VideoCapture, seconds: float) -> None:
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    target = int(cap.get(cv2.CAP_PROP_POS_FRAMES)) + int(round(seconds * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, min(target, total - 1) if total > 0 else target))


def main() -> None:
    args = parse_args()
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video: {args.video}")

    pipeline = Pipeline(fps=cap.get(cv2.CAP_PROP_FPS) or 30.0, model_path=args.model, view=args.view)
    cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(WINDOW_TITLE, pipeline.mouse_callback)

    frame_count = 0
    paused = False
    display = None
    try:
        while True:
            if not paused:
                ok, frame = cap.read()
                if not ok:
                    break
                frame_count += 1
                if frame_count % args.stride != 0:
                    continue
                display = pipeline.process_frame(frame)
            if display is None:
                continue

            h, w = display.shape[:2]
            cv2.resizeWindow(WINDOW_TITLE, max(1, int(w * args.scale)), max(1, int(h * args.scale)))
            cv2.imshow(WINDOW_TITLE, display)

            key = cv2.waitKeyEx(1)
            if key == -1:
                continue
            low = key & 0xFF
            if key in KEYS_LEFT or low in (ord("a"), ord("A")):
                seek(cap, -SEEK_SECONDS)
            elif key in KEYS_RIGHT or low in (ord("d"), ord("D")):
                seek(cap, SEEK_SECONDS)
            elif low == ord(" "):
                paused = not paused
            elif low == ord("q"):
                break
    finally:
        pipeline.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
