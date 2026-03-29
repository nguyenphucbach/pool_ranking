from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import List, Tuple

import cv2
from ultralytics import YOLO


Detection = Tuple[int, int, int, int, int, int, str, float]
LegacyDetection = Tuple[int, int, int, int, str, float]
CueStickDetection = Tuple[float, float, float, float, float, str]


_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_CUE_MODEL = _REPO_ROOT / "runs" / "detect" / "train5" / "weights" / "best.pt"


class YOLODetector:
    def __init__(
        self,
        model_path: str | Path = Path("runs/detect/train4/weights/best.pt"),
        conf_threshold: float = 0.05,
        min_conf_filter: float = 0.1,
        imgsz: int = 416,
        device: str = "cpu",
        inference_scale: float = 0.5,
        debug: bool = False,
        include_centers: bool = True,
        cue_model_path: str | Path | None = _DEFAULT_CUE_MODEL,
        cue_conf: float = 0.25,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"YOLO model not found at: {self.model_path}")

        self.conf_threshold = float(conf_threshold)
        self.min_conf_filter = float(min_conf_filter)
        self.imgsz = int(imgsz)
        self.device = str(device)
        self.inference_scale = float(inference_scale)
        self.debug = bool(debug)
        self.include_centers = bool(include_centers)
        self.model = YOLO(str(self.model_path))

        self.cue_conf = float(cue_conf)
        self.cue_model: YOLO | None = None
        if cue_model_path is not None:
            cp = Path(cue_model_path)
            if cp.exists():
                self.cue_model = YOLO(str(cp))
            elif self.debug:
                print(f"[YOLO] Cue model not found (optional): {cp}")

    def detect(self, frame, draw_boxes: bool = True) -> tuple:
        t0 = perf_counter()
        # Always draw on full-resolution copy; optional downscale is inference-only.
        output_frame = frame.copy()
        detections: List[Detection | LegacyDetection] = []

        infer_frame = frame
        scale = self.inference_scale
        if scale != 1.0:
            if not (0.05 <= scale <= 1.0):
                raise ValueError("inference_scale must be in the range [0.05, 1.0].")
            infer_frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

        results = self.model.predict(
            source=infer_frame,
            conf=self.conf_threshold,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )
        if not results:
            self._debug_report(0, t0)
            if self.debug:
                print("[YOLO WARNING] No detections in this frame")
                cv2.putText(
                    output_frame,
                    "NO DETECTIONS",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (0, 0, 255),
                    2,
                    cv2.LINE_AA,
                )
            return output_frame, detections

        r0 = results[0]
        names = getattr(self.model, "names", {}) or {}
        boxes = getattr(r0, "boxes", None)
        if boxes is None or len(boxes) == 0:
            self._debug_report(0, t0)
            if self.debug:
                print("[YOLO WARNING] No detections in this frame")
                cv2.putText(
                    output_frame,
                    "NO DETECTIONS",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (0, 0, 255),
                    2,
                    cv2.LINE_AA,
                )
            return output_frame, detections

        xyxy = boxes.xyxy
        confs = boxes.conf
        clss = boxes.cls

        for i in range(len(boxes)):
            x1f, y1f, x2f, y2f = (float(v) for v in xyxy[i].tolist())
            if scale != 1.0:
                inv = 1.0 / scale
                x1f, y1f, x2f, y2f = x1f * inv, y1f * inv, x2f * inv, y2f * inv

            x1, y1, x2, y2 = int(x1f), int(y1f), int(x2f), int(y2f)
            confidence = float(confs[i].item()) if confs is not None else 0.0
            if confidence < self.min_conf_filter:
                continue

            cls_id = int(clss[i].item()) if clss is not None else -1
            label = str(names.get(cls_id, cls_id))
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2

            if self.include_centers:
                detections.append((x1, y1, x2, y2, cx, cy, label, confidence))
            else:
                # Compatibility mode for components that still consume legacy tuples.
                detections.append((x1, y1, x2, y2, label, confidence))

            if draw_boxes:
                is_cue = label.lower() in {"cue", "cue_ball", "cueball", "white", "white_ball"}
                color = (255, 255, 255) if is_cue else (0, 255, 0)
                cv2.rectangle(output_frame, (x1, y1), (x2, y2), color, 1)

        self._debug_report(len(detections), t0)
        if self.debug and len(detections) == 0:
            print("[YOLO WARNING] No detections in this frame")
            cv2.putText(
                output_frame,
                "NO DETECTIONS",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )
        return output_frame, detections

    def detect_cue(self, frame) -> List[CueStickDetection]:
        """Separate cue-stick model; not merged with ball detections."""
        if self.cue_model is None:
            return []

        results = self.cue_model.predict(
            source=frame,
            conf=self.cue_conf,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )
        detections: List[CueStickDetection] = []
        if not results:
            return detections

        for r in results:
            boxes = getattr(r, "boxes", None)
            if boxes is None or len(boxes) == 0:
                continue
            xyxy = boxes.xyxy
            confs = boxes.conf
            for i in range(len(boxes)):
                x1, y1, x2, y2 = (float(v) for v in xyxy[i].tolist())
                conf = float(confs[i].item()) if confs is not None else 0.0
                detections.append((x1, y1, x2, y2, conf, "cue_stick"))

        return detections

    def _debug_report(self, detection_count: int, start_time: float) -> None:
        if not self.debug:
            return

        elapsed = perf_counter() - start_time
        fps = 1.0 / elapsed if elapsed > 0 else 0.0
        print(f"[YOLO] Detections: {detection_count}")
        print(f"[YOLO] FPS: {fps:.1f}")

