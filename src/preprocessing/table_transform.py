from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np


class TableTransformer:
    """Map image coordinates to a normalized table rectangle via homography."""

    def __init__(self) -> None:
        self.matrix: np.ndarray | None = None
        self.output_size: Tuple[int, int] = (800, 400)

    def set_table_corners(self, corners) -> None:
        # corners = [top-left, top-right, bottom-right, bottom-left]
        w, h = self.output_size
        dst = np.array(
            [[0, 0], [w, 0], [w, h], [0, h]],
            dtype=np.float32,
        )
        src = np.array(corners, dtype=np.float32)
        self.matrix = cv2.getPerspectiveTransform(src, dst)

    def transform_point(self, x: float, y: float) -> Tuple[int, int]:
        if self.matrix is None:
            return int(x), int(y)

        pt = np.array([[[x, y]]], dtype=np.float32)
        transformed = cv2.perspectiveTransform(pt, self.matrix)
        tx, ty = transformed[0][0]
        return int(tx), int(ty)

    def inverse_transform_point(self, x: float, y: float) -> Tuple[int, int]:
        """Map table-space coordinates back to image pixels (for overlay)."""
        if self.matrix is None:
            return int(x), int(y)

        inv = np.linalg.inv(self.matrix)
        pt = np.array([[[x, y]]], dtype=np.float32)
        transformed = cv2.perspectiveTransform(pt, inv.astype(np.float32))
        ix, iy = transformed[0][0]
        return int(ix), int(iy)
