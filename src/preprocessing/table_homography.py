from __future__ import annotations

from typing import Sequence, Tuple

import cv2
import numpy as np


class TableHomography:
    """
    Map image coordinates to a fixed top-down table rectangle using a homography.
    Manual source corners (image) → normalized destination (e.g. 1000×500).
    """

    def __init__(self, output_size: Tuple[int, int] = (1000, 500)) -> None:
        self.output_size: Tuple[int, int] = (int(output_size[0]), int(output_size[1]))
        self.matrix: np.ndarray | None = None
        self._src_corners: np.ndarray | None = None

    def set_source_corners(self, corners: Sequence[Sequence[float]]) -> None:
        """Set the four table corners in image space: [tl, tr, br, bl]."""
        w, h = self.output_size
        dst = np.array(
            [[0, 0], [w, 0], [w, h], [0, h]],
            dtype=np.float32,
        )
        self._src_corners = np.array(corners, dtype=np.float32)
        self.matrix = cv2.getPerspectiveTransform(self._src_corners, dst)

    def map_point(self, x: float, y: float) -> Tuple[int, int]:
        """Apply homography: image (x, y) → table-normalized coordinates."""
        if self.matrix is None:
            return int(x), int(y)
        pt = np.array([[[x, y]]], dtype=np.float32)
        out = cv2.perspectiveTransform(pt, self.matrix)
        mx, my = out[0][0]
        return int(mx), int(my)

    def inverse_map_point(self, x: float, y: float) -> Tuple[int, int]:
        """Table coordinates → image pixels (for overlays on the original frame)."""
        if self.matrix is None:
            return int(x), int(y)
        inv = np.linalg.inv(self.matrix)
        pt = np.array([[[x, y]]], dtype=np.float32)
        out = cv2.perspectiveTransform(pt, inv.astype(np.float32))
        ix, iy = out[0][0]
        return int(ix), int(iy)

    # Aliases for tracker / pipeline compatibility
    def transform_point(self, x: float, y: float) -> Tuple[int, int]:
        return self.map_point(x, y)

    def inverse_transform_point(self, x: float, y: float) -> Tuple[int, int]:
        return self.inverse_map_point(x, y)

    def warp_perspective(self, frame: np.ndarray) -> np.ndarray:
        """Warp the full frame into the normalized table view (debug / visualization)."""
        if self.matrix is None:
            return frame
        w, h = self.output_size
        return cv2.warpPerspective(frame, self.matrix, (w, h))
