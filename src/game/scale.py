"""Zoom-invariant thresholds derived from the mean ball radius in table space."""
import math


class TableScale:
    """Distances in table px (1000x500). Defaults hold until the first frame with balls."""

    def __init__(self) -> None:
        self.ball_radius_table_px = 12.0
        self.contact_distance = 25.0
        self.motion_jitter = 1.8
        self.pocket_radius = 54.0
        self.pocket_reach_px = 144.0  # a fast ball heading at a pocket may vanish this far out (blur)
        self.pocket_outer_radius_px = 52.0
        self.pocket_inner_radius_px = 30.0
        self.pocket_still_speed_px = 2.0
        self.prediction_error_threshold = 25.0
        self.cue_trajectory_noise_skip_px = 2.0
        self.cue_mapping_jump_reset_px = 150.0
        self.cue_contact_distance_px = 20.0

    def update(self, balls: list, mapper) -> None:
        """Recompute every threshold from the mean radius of this frame's ball boxes."""
        radii = []
        for x1, y1, x2, y2, cx, cy, _label, _conf in balls:
            r_img = ((float(x2) - float(x1)) + (float(y2) - float(y1))) / 4.0
            if r_img <= 0.5:
                continue
            tx, ty = mapper.map_point(float(cx), float(cy))
            tx2, ty2 = mapper.map_point(float(cx) + r_img, float(cy))
            radii.append(math.hypot(tx2 - tx, ty2 - ty))
        if not radii:
            return
        r = float(sum(radii) / len(radii))
        self.ball_radius_table_px = r
        self.contact_distance = r * 2.2
        self.motion_jitter = r * 0.15
        self.pocket_radius = r * 4.5
        self.pocket_reach_px = r * 12.0
        self.pocket_outer_radius_px = self.pocket_radius
        self.pocket_inner_radius_px = self.pocket_radius * (30.0 / 52.0)
        self.pocket_still_speed_px = max(self.motion_jitter * 1.5, 0.3)
        self.prediction_error_threshold = max(15.0, r * 2.0)
        self.cue_trajectory_noise_skip_px = max(1.0, self.motion_jitter)
        self.cue_mapping_jump_reset_px = max(80.0, r * 12.0)
        self.cue_contact_distance_px = max(12.0, r * 1.0)
