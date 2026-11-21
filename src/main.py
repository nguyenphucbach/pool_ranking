import cv2
from utils.video_utils import open_video, read_frame, show_frame, close_video
from core.pipeline import Pipeline

import os

# Set POOL_DEBUG_KEYS=1 to print raw OpenCV key codes (arrow / special keys need full int).
PLAYBACK_DEBUG_KEYS = os.environ.get("POOL_DEBUG_KEYS", "0") == "1"

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
VIDEO_PATH = os.path.join(BASE_DIR, "data", "raw", "pool.mp4")

WINDOW_TITLE = "Pool Video"
# Window size = frame size * scale (1.0 = native; 0.8 fits large monitors without OS zoom-cropping).
DISPLAY_SCALE = 0.8
# Must match the frame skip in the loop below (process 1 of every N read frames).
PROCESS_FRAME_STRIDE = 2
PLAYBACK_JUMP_SECONDS = 5.0

# OpenCV arrow keys: use full key from waitKeyEx (do not mask with 0xFF before compare).
PLAYBACK_KEY_LEFT = frozenset({81, 65361, 2424832})
PLAYBACK_KEY_RIGHT = frozenset({83, 65363, 2555904})


def _seek_video_seconds(cap: cv2.VideoCapture, delta_seconds: float) -> None:
    """Seek relative in the file so playback stays live (unlike buffer-only review)."""
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if fps <= 1e-6:
        fps = 30.0
    delta_frames = int(round(delta_seconds * fps))
    cur = cap.get(cv2.CAP_PROP_POS_FRAMES)
    total = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    if cur is None or cur < 0:
        return
    cur_i = int(cur)
    if total is not None and total > 0:
        new_f = max(0, min(cur_i + delta_frames, int(total) - 1))
    else:
        new_f = max(0, cur_i + delta_frames)
    cap.set(cv2.CAP_PROP_POS_FRAMES, new_f)


def _read_opencv_key() -> int:
    """Return full key code. Prefer waitKeyEx so arrow keys are not truncated to 8 bits."""
    wk_ex = getattr(cv2, "waitKeyEx", None)
    if wk_ex is not None:
        return int(wk_ex(1))
    return int(cv2.waitKey(1))


def main():
    cap = open_video(VIDEO_PATH)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if fps <= 1e-6:
        fps = 30.0
    pipeline = Pipeline(fps=fps)
    video_frame_id = 0
    ema_fps = 0.0
    paused = False
    last_display_frame = None

    cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(
        WINDOW_TITLE,
        pipeline.mouse_callback,
    )

    while True:
        if not paused:
            ret, frame = read_frame(cap)

            if not ret:
                break

            video_frame_id += 1
            if video_frame_id % PROCESS_FRAME_STRIDE != 0:
                continue

            processed_frame = pipeline.process_frame(frame)
            last_display_frame = processed_frame

        if last_display_frame is None:
            continue

        display_frame = last_display_frame

        h, w = display_frame.shape[:2]
        try:
            cv2.resizeWindow(
                WINDOW_TITLE,
                max(1, int(w * DISPLAY_SCALE)),
                max(1, int(h * DISPLAY_SCALE)),
            )
        except cv2.error:
            pass
        show_frame(WINDOW_TITLE, display_frame)

        key = _read_opencv_key()
        if PLAYBACK_DEBUG_KEYS and key != -1:
            print(
                f"[POOL_DEBUG_KEYS] raw={key}  hex=0x{key & 0xFFFFFFFF:08X}  "
                f"low_byte={key & 0xFF}"
            )
        low = key & 0xFF
        if key != -1:
            go_left = key in PLAYBACK_KEY_LEFT or low in (ord("a"), ord("A"))
            go_right = key in PLAYBACK_KEY_RIGHT or low in (ord("d"), ord("D"))
            if go_left:
                _seek_video_seconds(cap, -PLAYBACK_JUMP_SECONDS)
            elif go_right:
                _seek_video_seconds(cap, PLAYBACK_JUMP_SECONDS)
            elif low == ord(" "):
                paused = not paused
            elif low == ord("q"):
                break

    close_video(cap)


if __name__ == "__main__":
    main()