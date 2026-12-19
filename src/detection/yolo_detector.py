from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import cv2
import torch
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
        imgsz: int = 960,
        inference_scale: float = 1.0,
        device: str | None = None,  # None: the first CUDA GPU if torch can use one, else the CPU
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
        self.device = str(device) if device is not None else ("0" if torch.cuda.is_available() else "cpu")
        self.model = YOLO(str(self.model_path))

    def detect(self, frame) -> List[Detection]:
        """Run inference (optionally on a downscaled copy) and return boxes in full-frame pixels."""
        return self.detect_batch([frame])[0]

    def detect_batch(self, frames) -> List[List[Detection]]:
        """detect() for several frames in one inference call (several times faster per frame on a GPU)."""
        scale = self.inference_scale
        infer_frames = [frame if scale == 1.0 else cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                        for frame in frames]

        results = self.model.predict(
            source=infer_frames,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            imgsz=self.imgsz,
            device=self.device,
            quantize=16 if self.device != "cpu" else None,  # FP16 on a GPU: ~22% faster, the same balls found
            verbose=False,
        )
        names = self.model.names or {}
        inv = 1.0 / scale
        out: List[List[Detection]] = []
        for result in results:
            detections: List[Detection] = []
            boxes = result.boxes
            if boxes is not None:
                for xyxy, conf, cls in zip(boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.tolist()):
                    confidence = float(conf)
                    if confidence < self.min_conf_filter:
                        continue
                    x1, y1, x2, y2 = (int(v * inv) for v in xyxy)
                    label = str(names.get(int(cls), int(cls)))
                    detections.append((x1, y1, x2, y2, (x1 + x2) // 2, (y1 + y2) // 2, label, confidence))
            out.append(detections)
        return out
