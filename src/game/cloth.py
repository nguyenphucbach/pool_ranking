"""Is a table spot showing bare cloth?

Tells a ball that left a spot (rolled on, or potted: the cloth is visible again) from one that is
only hidden (a player, arm or cue covers the spot).
"""
import cv2
import numpy as np


class ClothCheck:
    def __init__(self, tolerance: float = 20.0, bare_fraction: float = 0.5) -> None:
        self.tolerance = tolerance  # max LAB distance from the cloth color
        self.bare_fraction = bare_fraction  # share of cloth-colored pixels for a spot to count as bare
        self.color: np.ndarray | None = None  # median cloth color (LAB)

    @property
    def ready(self) -> bool:
        return self.color is not None

    def learn(self, frame, table_polygon) -> None:
        """Cloth color = median color inside the table outline (robust to a few balls or a passing arm)."""
        mask = np.zeros(frame.shape[:2], np.uint8)
        cv2.fillPoly(mask, [np.asarray(table_polygon, np.int32)], 255)
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        self.color = np.median(lab[mask > 0], axis=0).astype(np.float32)

    def is_bare(self, frame, mapper, tx: float, ty: float, ball_radius: float) -> bool:
        """True if the image patch at table point (tx, ty) is mostly cloth. The patch is the middle 60% of a
        ball: a ball's center is at least one radius from the cushion, so even next to a rail it is all cloth."""
        if self.color is None:
            return False
        cx, cy = mapper.inverse_map_point(tx, ty)
        rx = abs(mapper.inverse_map_point(tx + ball_radius, ty)[0] - cx)
        ry = abs(mapper.inverse_map_point(tx, ty + ball_radius)[1] - cy)
        r = max(2, int(round(0.6 * max(rx, ry))))
        h, w = frame.shape[:2]
        patch = frame[max(0, cy - r):min(h, cy + r + 1), max(0, cx - r):min(w, cx + r + 1)]
        if patch.size == 0:
            return False
        lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
        close = np.linalg.norm(lab - self.color, axis=1) < self.tolerance
        return float(close.mean()) >= self.bare_fraction
