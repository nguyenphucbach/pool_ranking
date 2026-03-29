from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np


class TableMapper:
    """Homography from image table region to a fixed 1000×500 top-down coordinate system."""

    DST_W = 1000
    DST_H = 500

    def __init__(self, debug: bool = False) -> None:
        self.H: Optional[np.ndarray] = None
        self.debug = bool(debug)

    def set_manual_corners(self, src_pts: np.ndarray) -> None:
        """
        src_pts: np.float32 shape (4, 2)
        Order: [top-left, top-right, bottom-right, bottom-left]
        """
        src = np.asarray(src_pts, dtype=np.float32).reshape(4, 2)
        dst_pts = np.float32(
            [
                [0, 0],
                [self.DST_W, 0],
                [self.DST_W, self.DST_H],
                [0, self.DST_H],
            ]
        )
        self.H = cv2.getPerspectiveTransform(src, dst_pts)

    def detect_table_corners(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """Detect table edges and return 4 corner points in image space, or None."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blur, 50, 150)

        lines = cv2.HoughLinesP(
            edges,
            rho=1,
            theta=np.pi / 180,
            threshold=100,
            minLineLength=200,
            maxLineGap=50,
        )

        if lines is None or len(lines) == 0:
            return None

        pts = []
        for l in lines:
            x1, y1, x2, y2 = l[0]
            pts.append([x1, y1])
            pts.append([x2, y2])

        pts = np.array(pts, dtype=np.float32)
        if len(pts) < 3:
            return None

        hull = cv2.convexHull(pts)
        epsilon = 0.02 * cv2.arcLength(hull, True)
        approx = cv2.approxPolyDP(hull, epsilon, True)
        corners = approx.reshape(-1, 2).astype(np.float32)

        if len(corners) < 4:
            return None

        if len(corners) > 4:
            rect = cv2.minAreaRect(hull.astype(np.float32))
            box = cv2.boxPoints(rect)
            corners = box.astype(np.float32)

        if corners.shape[0] != 4:
            return None

        return self.order_points(corners)

    def order_points(self, pts: np.ndarray) -> np.ndarray:
        """Sort 4 points into [tl, tr, br, bl]."""
        pts = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
        rect = np.zeros((4, 2), dtype=np.float32)

        s = pts.sum(axis=1)
        rect[0] = pts[np.argmin(s)]
        rect[2] = pts[np.argmax(s)]

        diff = np.diff(pts, axis=1)
        rect[1] = pts[np.argmin(diff)]
        rect[3] = pts[np.argmax(diff)]

        return rect

    def compute_homography(self, frame: np.ndarray) -> bool:
        corners = self.detect_table_corners(frame)
        if corners is None:
            print("[TableMapper] Auto detection failed, use manual corners")
            return False
        self.set_manual_corners(corners)
        return True

    def map_point(self, x: float, y: float) -> Tuple[int, int]:
        if self.H is None:
            return int(x), int(y)
        pts = np.array([[[x, y]]], dtype=np.float32)
        mapped = cv2.perspectiveTransform(pts, self.H)
        return int(mapped[0][0][0]), int(mapped[0][0][1])

    def inverse_map_point(self, x: float, y: float) -> Tuple[int, int]:
        """Table coords → image (for overlays)."""
        if self.H is None:
            return int(x), int(y)
        inv = np.linalg.inv(self.H)
        pts = np.array([[[x, y]]], dtype=np.float32)
        out = cv2.perspectiveTransform(pts, inv.astype(np.float32))
        return int(out[0][0][0]), int(out[0][0][1])

    def warp_frame(self, frame: np.ndarray) -> np.ndarray:
        if self.H is None:
            return frame
        return cv2.warpPerspective(frame, self.H, (self.DST_W, self.DST_H))
