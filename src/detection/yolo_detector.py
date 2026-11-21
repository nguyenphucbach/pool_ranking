from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import cv2
from ultralytics import YOLO

# (x1, y1, x2, y2, cx, cy, label, confidence) in image pixels
Detection = Tuple[int, int, int, int, int, int, str, float]

DEFAULT_MODEL = Path("runs/detect/train6/weights/best.pt")


class YOLODetector:
    """Ultralytics YOLO wrapper. Classes: ball, cue (stick), cueball."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL,
        conf_threshold: float = 0.05,
        min_conf_filter: float = 0.1,
        iou_threshold: float = 0.3,
        imgsz: int = 416,
        inference_scale: float = 0.5,
        device: str = "cpu",
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"YOLO model not found at: {self.model_path}")
        if not (0.05 <= inference_scale <= 1.0):
            raise ValueError("inference_scale must be in the range [0.05, 1.0].")
        self.conf_threshold = float(conf_threshold)
        self.min_conf_filter = float(min_conf_filter)
        self.iou_threshold = float(iou_threshold)
        self.imgsz = int(imgsz)
        self.inference_scale = float(inference_scale)
        self.device = str(device)
        self.model = YOLO(str(self.model_path))

    def detect(self, frame) -> List[Detection]:
        """Run inference (optionally on a downscaled copy) and return boxes in full-frame pixels."""
        scale = self.inference_scale
        infer_frame = frame
        if scale != 1.0:
            infer_frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

        results = self.model.predict(
            source=infer_frame,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )
        if not results or results[0].boxes is None:
            return []

        boxes = results[0].boxes
        names = self.model.names or {}
        inv = 1.0 / scale
        detections: List[Detection] = []
        for xyxy, conf, cls in zip(boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.tolist()):
            confidence = float(conf)
            if confidence < self.min_conf_filter:
                continue
            x1, y1, x2, y2 = (int(v * inv) for v in xyxy)
            label = str(names.get(int(cls), int(cls)))
            detections.append((x1, y1, x2, y2, (x1 + x2) // 2, (y1 + y2) // 2, label, confidence))
        return detections
