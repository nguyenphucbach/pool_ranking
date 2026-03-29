# Pool ranking (computer vision)

## Overview

Goal: analyze pool (billiards) gameplay video and eventually support **player skill ranking** from real tournament-style footage (cuts, angles, overlays). The **currently implemented** stack focuses on **ball detection, table-normalized tracking, stable IDs**, and **basic shot/cue visualization** in `Pipeline` so later stages (richer shot analytics, metrics, ranking) can build on consistent per-ball identity.

---

## What is implemented today

End-to-end path in `src/main.py` → `core.pipeline.Pipeline`:

1. **Video input** — reads frames from `data/raw/pool.mp4` (configurable in `main.py`).
2. **Scene-change hint** — frame differencing; large jumps extend tracker “freeze” to reduce bad matches after cuts and clears cue/target trajectory state.
3. **Table normalization** — `preprocessing.table_mapper.TableMapper` maps detection centers into a fixed **1000×500** top-down table space via homography:
   - **Preferred:** automatic corner estimate (edges / Hough / hull).
   - **Fallback:** manual quadrilateral (defaults in `pipeline.py` if auto fails).
4. **Detection** — `detection.yolo_detector.YOLODetector` (Ultralytics YOLO). Inference runs with `draw_boxes=False`; **bounding boxes and labels are drawn by the pipeline** on the display frame.
5. **Tracking** — `tracking.ball_tracker.BallTracker` runs in **table coordinates** (when `mapped_positions` are passed):
   - Greedy association using distance, **Bhattacharyya distance on 16-bin normalized H hue histograms**, motion, confidence.
   - **Spatial anchors** per track (EMA while nearly static) with extra anchor term in the score; higher anchor weight when static.
   - **Identity lock** after **under 2 px** displacement for **10** consecutive matched frames: nearest-detection only (no greedy swap / color re-ID for that track).
   - Color re-ID, temporal history revive, and **lost-track** buffer with TTL for re-identification across gaps.
6. **ID stabilization** — `tracking.id_stabilizer.IDStabilizer` (majority vote over recent raw IDs per **spatial slot**). Downstream **drawing and CSV logging** use stabilized IDs. Set `IDStabilizer(debug=True)` to log `[ID_STABLE] raw=…, stable=…` when they differ.
7. **Shot activity** — `Pipeline` flags **shot active** from robust motion (median-drift–adjusted ball motion). While active, overlays emphasize moving balls.
8. **Cue strike & paths (table space)** — heuristics for **cue strike** (speed spike, soft cue-stick proximity, cue–object contact). After a strike, the **first object ball** that moves is tracked as the **target**; its path is drawn in red. The **cue ball path** is drawn in cyan with:
   - Short **velocity-based prediction** when the cue label drops for a frame (step capped; large velocity falls back to holding the last position).
   - **Correction after prediction**: if detection returns far from the predicted point, the bad predicted vertex is dropped and velocity is reset (reduces rail-bounce artifacts).
   - **EMA smoothing** on stored trajectory points (`cue_smooth_alpha`, default 0.7) plus a small **minimum step** filter to reduce jitter.
9. **Pocket hints** — pocket-zone logic and UI-oriented events (tune radii and waits in `pipeline.py`).
10. **Outputs** — append-only CSV `outputs/logs/detections.csv` (`frame_id`, `ball_id`, `x`, `y`, `label`) on every 5th pipeline frame; on-screen IDs use **inverse homography** back to image space for labels.

**Not implemented yet** as full products: learned ranking rules, export reports, and a dedicated shot classifier module (`src/features/shot_detector.py` exists but is not wired into `main` / `Pipeline`).

---

## Project structure (actual)

```
pool-ranking/
├── data/
│   ├── raw/                 # e.g. pool.mp4
│   └── dataset/             # YOLO training data / Roboflow exports
├── outputs/
│   └── logs/                # detections.csv (created at runtime)
├── runs/detect/.../weights/ # YOLO weights (train your own or copy best.pt)
├── src/
│   ├── main.py              # CLI: video loop, FPS, display, seek keys
│   ├── core/
│   │   └── pipeline.py      # Mapper → YOLO → tracker → stabilizer → overlays
│   ├── detection/
│   │   ├── yolo_detector.py
│   │   ├── ball_detection.py
│   │   └── extract.py
│   ├── features/
│   │   └── shot_detector.py # optional / not wired to main yet
│   ├── preprocessing/
│   │   ├── table_mapper.py  # Homography (auto + manual corners)
│   │   ├── table_homography.py
│   │   ├── table_transform.py
│   │   └── scene_detection.py
│   ├── tracking/
│   │   ├── ball_tracker.py
│   │   └── id_stabilizer.py
│   └── utils/
│       └── video_utils.py
└── README.md
```

---

## Requirements

- Python 3.10+ recommended  
- **OpenCV** (`cv2`), **NumPy**, **Ultralytics** (`pip install ultralytics`)

PyTorch is pulled in as a dependency of Ultralytics; use a CUDA build if you want GPU inference.

---

## How to run

1. Place a trained YOLO weights file where `YOLODetector` expects it, or change the constructor in `Pipeline` / `YOLODetector` default `model_path` (currently `runs/detect/train4/weights/best.pt` relative to the **current working directory** when the process starts).
2. Put your video at `data/raw/pool.mp4` or edit `VIDEO_PATH` in `src/main.py`.
3. From the **`src`** directory (so package imports resolve):

```bash
cd src
python main.py
```

Press **q** to quit. The app skips frames according to `PROCESS_FRAME_STRIDE` in `main.py` (default: process every other frame) for speed; adjust if needed.

---

## Configuration notes

| Area | Where to change |
|------|------------------|
| YOLO model path | `YOLODetector(..., model_path=...)` in `pipeline.py` or default in `yolo_detector.py` |
| Manual table corners (fallback) | `pipeline.py` (`set_manual_corners` after failed auto-detect) |
| Warped table debug window | `Pipeline.show_warped_debug = True` |
| Scene-cut sensitivity | `Pipeline.scene_change_threshold` |
| Stabilizer debug prints | `IDStabilizer(debug=True)` in `pipeline.py` |
| Cue trajectory smoothing | `Pipeline.cue_smooth_alpha` (higher = more responsive) |
| Prediction / bounce correction | `Pipeline.prediction_error_threshold`, velocity cap (`< 20` px/frame) in `_prepare_cue_position` |
| Trajectory noise skip | `Pipeline.cue_trajectory_noise_skip_px` |

Homography destination size is **1000×500** (`TableMapper.DST_W` / `DST_H`).

---

## Handling real tournament video

The tracker and stabilizer are aimed at **stable IDs** across mild viewpoint change and short dropouts. Large scene changes still use **frame-diff → freeze**; tune thresholds and manual corners for your camera layout.

---

## Roadmap (from original vision)

- Richer preprocessing (gameplay vs non-game, replays)
- Deeper shot and event detection (wire or replace `features/shot_detector.py`)
- Feature extraction and rule-based or learned **ranking**
- Annotated export video and reports under `outputs/`

---

## Status

**Active development** — detection, table-normalized tracking, ID stabilization, and cue/target trajectory overlays are wired; full ranking and tournament analytics are not.
