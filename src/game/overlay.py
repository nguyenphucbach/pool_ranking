"""Drawing only: every function paints onto an image and changes no game state."""
import cv2
import numpy as np

from game.labels import is_cueball

WHITE = (255, 255, 255)
GREEN = (0, 255, 0)
YELLOW = (0, 255, 255)
RED = (0, 0, 255)
GRAY = (100, 100, 100)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def draw_setup_prompt(frame, click_points: list):
    out = frame.copy()
    cv2.putText(out, f"CLICK 4 TABLE CORNERS ({len(click_points)}/4)  - press q to quit",
                (20, 40), FONT, 0.8, YELLOW, 2, cv2.LINE_AA)
    for i, (px, py) in enumerate(click_points):
        cv2.circle(out, (px, py), 6, YELLOW, -1)
        cv2.putText(out, str(i + 1), (px + 8, py - 8), FONT, 0.7, YELLOW, 2, cv2.LINE_AA)
    if len(click_points) >= 2:
        pts = np.array(click_points, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(out, [pts], False, YELLOW, 2)
    return out


def draw_active_cue(img, active_cue) -> None:
    _i, x1, y1, x2, y2, _d = active_cue
    cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), GREEN, 3)


def draw_path(img, mapper, path: list, color, thickness: int) -> None:
    """Polyline of table-space points, mapped back to image pixels."""
    for (x1, y1), (x2, y2) in zip(path, path[1:]):
        p1 = mapper.inverse_map_point(float(x1), float(y1))
        p2 = mapper.inverse_map_point(float(x2), float(y2))
        cv2.line(img, p1, p2, color, thickness, cv2.LINE_AA)


def draw_overlay(out, mapper, objects: list, moving_ids: set, *, ball_radius: float, shot_active: bool,
                 shot_state: str, target_path, show_strike: bool, table_polygon,
                 balls_on_table: int, potted: int, seen: int, mismatch: bool, swatches=()) -> None:
    """Ball boxes, moving-ball IDs, target path (None = no target), HUD text and the table outline."""
    # Boxes come from tracked balls (so a ball missed by YOLO for a frame or two does not blink);
    # the box size is the table-space ball radius projected back into the image. During a shot, still balls are gray.
    for tid, x, y, lab in objects:
        cx, cy = mapper.inverse_map_point(x, y)
        rx = abs(mapper.inverse_map_point(x + ball_radius, y)[0] - cx)
        ry = abs(mapper.inverse_map_point(x, y + ball_radius)[1] - cy)
        r = max(3, int(round(max(rx, ry))))
        if shot_active and tid not in moving_ids:
            color = GRAY
        else:
            color = WHITE if is_cueball(lab) else GREEN
        cv2.rectangle(out, (cx - r, cy - r), (cx + r, cy + r), color, 1)

    # IDs of moving balls only.
    for tid, x, y, lab in objects:
        if tid not in moving_ids:
            continue
        ix, iy = mapper.inverse_map_point(x, y)
        if is_cueball(lab):
            text, color = f"CUE {tid}", WHITE
        else:
            text, color = f"{tid}", GREEN if shot_active else YELLOW
        cv2.putText(out, text, (ix, max(0, iy - 8)), FONT, 0.5, color, 2, cv2.LINE_AA)

    if target_path is not None:
        draw_path(out, mapper, target_path, RED, 3)

    if show_strike:
        cv2.putText(out, "CUE STRIKE", (20, 80), FONT, 1.0, YELLOW, 3, cv2.LINE_AA)
    cv2.putText(out, f"SHOT: {shot_state}", (20, 40), FONT, 0.8,
                GREEN if shot_active else RED, 2, cv2.LINE_AA)
    cv2.polylines(out, [table_polygon.reshape((-1, 1, 2))], isClosed=True, color=GREEN, thickness=2)

    # On table = total - potted; Seen = balls counted in the image (visible + hidden). Red when they disagree.
    text = f"On table (incl. cue): {balls_on_table}   Seen: {seen}   Potted: {potted}"
    (tw, th), _ = cv2.getTextSize(text, FONT, 0.8, 2)
    w = out.shape[1]
    cv2.rectangle(out, (w - tw - 30, 10), (w - 10, 10 + th + 20), (0, 0, 0), -1)
    cv2.putText(out, text, (w - tw - 20, 10 + th + 5), FONT, 0.8, RED if mismatch else YELLOW, 2, cv2.LINE_AA)

    # One dot per learned ball (its own color); a ball not on the table is drawn hollow and crossed out.
    y = 10 + th + 40
    for k, (bgr, on) in enumerate(swatches):
        x = w - 25 - 26 * (len(swatches) - 1 - k)
        cv2.circle(out, (x, y), 10, bgr, -1 if on else 2, cv2.LINE_AA)
        cv2.circle(out, (x, y), 10, WHITE, 1, cv2.LINE_AA)
        if not on:
            cv2.line(out, (x - 8, y - 8), (x + 8, y + 8), RED, 2, cv2.LINE_AA)
