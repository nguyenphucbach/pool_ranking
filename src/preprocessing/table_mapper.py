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

    @staticmethod
    def _intersect_lines(
        line1: tuple[float, float, float, float],
        line2: tuple[float, float, float, float],
    ) -> Optional[tuple[float, float]]:
        """Return intersection of two infinite 2D lines, or None if nearly parallel."""
        x1, y1, x2, y2 = line1
        x3, y3, x4, y4 = line2
        den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
        if abs(den) < 1e-6:
            return None
        det1 = x1 * y2 - y1 * x2
        det2 = x3 * y4 - y3 * x4
        px = (det1 * (x3 - x4) - (x1 - x2) * det2) / den
        py = (det1 * (y3 - y4) - (y1 - y2) * det2) / den
        return (float(px), float(py))

    def detect_table_corners_edges_quad(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """Detect the table from Hough rail lines (dark border) and intersect into a quadrilateral."""
        frame_h, frame_w = frame.shape[:2]
        offset_y = int(0.3 * frame_h)
        roi = frame[offset_y:frame_h, :]
        if roi.size == 0:
            return None

        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        lower_dark = np.array([0, 0, 0], dtype=np.uint8)
        upper_dark = np.array([180, 255, 80], dtype=np.uint8)
        mask_dark = cv2.inRange(hsv, lower_dark, upper_dark)
        kernel = np.ones((5, 5), np.uint8)
        mask_dark = cv2.morphologyEx(mask_dark, cv2.MORPH_CLOSE, kernel)
        edges = cv2.Canny(mask_dark, 50, 150)

        lines = cv2.HoughLinesP(
            edges,
            rho=1,
            theta=np.pi / 180,
            threshold=80,
            minLineLength=150,
            maxLineGap=20,
        )
        if lines is None or len(lines) == 0:
            return None

        horizontal_lines: list[tuple[float, float, float, float]] = []
        vertical_lines: list[tuple[float, float, float, float]] = []
        for l in lines:
            x1, y1, x2, y2 = [float(v) for v in l[0]]
            if abs(y1 - y2) < 20.0:
                horizontal_lines.append((x1, y1, x2, y2))
            elif abs(x1 - x2) < 20.0:
                vertical_lines.append((x1, y1, x2, y2))

        if not horizontal_lines or not vertical_lines:
            return None

        top = min(horizontal_lines, key=lambda ln: (ln[1] + ln[3]) * 0.5)
        bottom = max(horizontal_lines, key=lambda ln: (ln[1] + ln[3]) * 0.5)
        left = min(vertical_lines, key=lambda ln: (ln[0] + ln[2]) * 0.5)
        right = max(vertical_lines, key=lambda ln: (ln[0] + ln[2]) * 0.5)

        tl = self._intersect_lines(top, left)
        tr = self._intersect_lines(top, right)
        br = self._intersect_lines(bottom, right)
        bl = self._intersect_lines(bottom, left)
        if any(pt is None for pt in (tl, tr, br, bl)):
            return None

        corners_roi = np.array([tl, tr, br, bl], dtype=np.float32)
        corners = corners_roi.copy()
        corners[:, 1] += float(offset_y)

        if np.any(corners[:, 0] < 0) or np.any(corners[:, 0] >= frame_w):
            return None
        if np.any(corners[:, 1] < 0) or np.any(corners[:, 1] >= frame_h):
            return None

        x = corners[:, 0]
        y = corners[:, 1]
        area = 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
        frame_area = float(frame_h * frame_w)
        if not (30000.0 < area < 0.9 * frame_area):
            return None

        return self.order_points(corners)

    def detect_table_corners_center_grow(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """Detect table by center-connected cloth region, then fit 4 corners.

        Strategy:
        - sample a center patch to estimate cloth HSV
        - build an adaptive HSV mask around that estimate
        - keep only the connected component that contains the center pixel
        - approximate the region boundary to a 4-point polygon (perspective trapezoid)
        """
        h, w = frame.shape[:2]
        if h < 10 or w < 10:
            return None

        cx, cy = w // 2, h // 2
        p = 20
        y0 = max(0, cy - p)
        y1 = min(h, cy + p)
        x0 = max(0, cx - p)
        x1 = min(w, cx + p)
        if (y1 - y0) < 5 or (x1 - x0) < 5:
            return None

        center_patch = frame[y0:y1, x0:x1]
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        patch_hsv = cv2.cvtColor(center_patch, cv2.COLOR_BGR2HSV)
        mean_hsv = np.mean(patch_hsv.reshape(-1, 3), axis=0)

        lower = mean_hsv - np.array([10, 40, 40], dtype=np.float32)
        upper = mean_hsv + np.array([10, 80, 80], dtype=np.float32)
        lower = np.clip(lower, 0, 255).astype(np.uint8)
        upper = np.clip(upper, 0, 255).astype(np.uint8)

        mask = cv2.inRange(hsv, lower, upper)
        kernel = np.ones((7, 7), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        if num_labels <= 1:
            return None
        center_label = int(labels[cy, cx])
        if center_label <= 0:
            return None

        comp_area = int(stats[center_label, cv2.CC_STAT_AREA])
        frame_area = int(h * w)
        if comp_area < 50000 or comp_area > int(0.9 * frame_area):
            return None

        comp_mask = (labels == center_label).astype(np.uint8) * 255

        contours, _ = cv2.findContours(
            comp_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if not contours:
            return None
        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) < 50000:
            return None

        epsilon = 0.02 * cv2.arcLength(largest, True)
        approx = cv2.approxPolyDP(largest, epsilon, True)
        pts: Optional[np.ndarray] = None
        if len(approx) == 4:
            pts = approx.reshape(4, 2).astype(np.float32)
        else:
            hull = cv2.convexHull(largest)
            epsilon = 0.02 * cv2.arcLength(hull, True)
            approx2 = cv2.approxPolyDP(hull, epsilon, True)
            if len(approx2) == 4:
                pts = approx2.reshape(4, 2).astype(np.float32)

        if pts is None:
            return None

        # Sanity: all points should lie within the frame bounds.
        if np.any(pts[:, 0] < 0) or np.any(pts[:, 0] >= w):
            return None
        if np.any(pts[:, 1] < 0) or np.any(pts[:, 1] >= h):
            return None

        return self.order_points(pts)

    def detect_table_corners_hsv(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """Detect table region using HSV saturation/value + spatial constraints.

        Works for blue/green and gray cloth by relying on:
        - moderate saturation and brightness
        - restricting to the lower part of the frame
        - table-like position/aspect ratio constraints
        """
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        sat = hsv[:, :, 1]
        val = hsv[:, :, 2]

        mask_sat = cv2.inRange(sat, 30, 255)
        mask_val = cv2.inRange(val, 80, 255)
        mask = cv2.bitwise_and(mask_sat, mask_val)

        frame_h, frame_w = frame.shape[:2]
        # Ignore upper portion (lights/crowd/score overlays).
        mask[: int(0.35 * frame_h), :] = 0
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if not contours:
            return None
        frame_area = float(frame_h * frame_w)

        candidates: list[np.ndarray] = []
        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if not (50000.0 < area < 0.6 * frame_area):
                continue

            x, y, w, h = cv2.boundingRect(cnt)
            if w <= 0 or h <= 0:
                continue

            cx = x + (w / 2.0)
            cy = y + (h / 2.0)
            if abs(cx - (frame_w / 2.0)) >= frame_w * 0.3:
                continue
            if abs(cy - (frame_h / 2.0)) >= frame_h * 0.3:
                continue

            ratio = float(w) / float(h)
            if not (1.5 < ratio < 2.5):
                continue

            candidates.append(cnt)

        if not candidates:
            return None

        def _score(c: np.ndarray) -> float:
            area = float(cv2.contourArea(c))
            x, y, w, h = cv2.boundingRect(c)
            cx = x + (w / 2.0)
            cy = y + (h / 2.0)
            dx = (cx - (frame_w / 2.0)) / max(1.0, frame_w)
            dy = (cy - (frame_h / 2.0)) / max(1.0, frame_h)
            dist_norm = float(np.hypot(dx, dy))
            return area - (dist_norm * frame_area * 0.05)

        table_contour = max(candidates, key=_score)
        epsilon = 0.02 * cv2.arcLength(table_contour, True)
        approx = cv2.approxPolyDP(table_contour, epsilon, True)
        if len(approx) != 4:
            return None
        corners = approx.reshape(4, 2).astype(np.float32)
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
        corners = self.detect_table_corners_center_grow(frame)
        if corners is None:
            corners = self.detect_table_corners_edges_quad(frame)
        if corners is None:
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
