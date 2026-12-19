from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np


class TableMapper:
    """Homography from the image table quad to a fixed 1000x500 top-down table space."""

    DST_W = 1000
    DST_H = 500

    def __init__(self) -> None:
        self.H: Optional[np.ndarray] = None

    def set_manual_corners(self, src_pts: np.ndarray, end_view: bool = False) -> None:
        """src_pts: (4, 2) image corners in order [top-left, top-right, bottom-right, bottom-left].

        Table space is always long side = DST_W. With a side view the long rails run left-right in the
        image; with an end view (camera behind a short rail) they run into the depth of the image, so the
        corners are rotated by one: the left rail (bottom-left -> top-left) becomes the table's top edge.
        """
        src = np.asarray(src_pts, dtype=np.float32).reshape(4, 2)
        if end_view:
            src = np.roll(src, 1, axis=0)  # [bl, tl, tr, br]
        dst = np.float32([[0, 0], [self.DST_W, 0], [self.DST_W, self.DST_H], [0, self.DST_H]])
        self.H = cv2.getPerspectiveTransform(src, dst)

    @staticmethod
    def order_points(pts: np.ndarray) -> np.ndarray:
        """Sort 4 points into [tl, tr, br, bl]: the two highest in the image are the top ones, each pair left to
        right. (Sorting by x + y and x - y broke on a side view seen at a low angle: the far rail is much shorter
        than the near one, so the near-left corner has a smaller x + y than the far-left one.)"""
        pts = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
        by_y = pts[np.argsort(pts[:, 1], kind="stable")]
        top = by_y[:2][np.argsort(by_y[:2, 0])]
        bottom = by_y[2:][np.argsort(by_y[2:, 0])]
        return np.array([top[0], top[1], bottom[1], bottom[0]], dtype=np.float32)

    def map_point(self, x: float, y: float) -> Tuple[int, int]:
        """Image -> table coordinates."""
        if self.H is None:
            return int(x), int(y)
        out = cv2.perspectiveTransform(np.array([[[x, y]]], dtype=np.float32), self.H)
        return int(out[0][0][0]), int(out[0][0][1])

    def inverse_map_point(self, x: float, y: float) -> Tuple[int, int]:
        """Table -> image coordinates (for overlays)."""
        if self.H is None:
            return int(x), int(y)
        if getattr(self, "_inv_of", None) is not self.H:  # inverted once per homography, not once per point
            self._inv, self._inv_of = np.linalg.inv(self.H).astype(np.float32), self.H
        out = cv2.perspectiveTransform(np.array([[[x, y]]], dtype=np.float32), self._inv)
        return int(out[0][0][0]), int(out[0][0][1])

    def warp_frame(self, frame: np.ndarray) -> np.ndarray:
        if self.H is None:
            return frame
        return cv2.warpPerspective(frame, self.H, (self.DST_W, self.DST_H))
