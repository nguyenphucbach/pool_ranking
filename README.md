# Pool ranking (computer vision)

## Overview

Goal: analyze pool (billiards) gameplay video and eventually support **player skill ranking** from real tournament-style footage (cuts, angles, overlays). The **currently implemented** stack focuses on **ball detection, table-normalized tracking, stable IDs**, and **shot/cue visualization** in `Pipeline` so later stages (richer shot analytics, metrics, ranking) can build on consistent per-ball identity.

---

## Detection & tracking (software view)

This is the **runtime contract** between components: each stage consumes structured data from the previous one and stays agnostic of UI/analytics above `Pipeline`.

### Coordinate spaces

| Space | Role |
|--------|------|
| **Image (pixel)** | YOLO input/output: boxes `(x1,y1,x2,y2)`, optional centers, class names, confidence. |
| **Table (warped)** | Fixed canvas **1000×500** (`TableMapper`): centers used for **association**, **physics-style logic**, and **CSV** (`x`, `y`). Homography `H` maps image → table; inverse maps table → image for drawing. |

Keeping detection in pixels and tracks in table space avoids mixing units in the tracker’s cost functions.

### Detection path (`YOLODetector` → `Pipeline`)

1. **Load frames**; optional **scene-change** gate clears fragile state when the frame differs too much from the previous grayscale.
2. **Homography** is ensured once per session (auto corners or manual quad).
3. **Ball model** runs on the BGR frame (`detect(..., draw_boxes=False)`). Detections are **filtered** (confidence, box size, point inside table margin after mapping).
4. For each kept detection, **center** `(cx, cy)` is mapped with `mapper.map_point` → **`(mx, my)`** in table coordinates. The list `mapped_positions` is **aligned by index** with the filtered detection list passed into the tracker.
5. A **second model** (cue stick / tip) may run (`detect_cue`) for strike heuristics; that path is separate from ball tracks.

**Classes** (from `data/dataset/data.yaml`): `ball`, `cue`, `cueball` — three heads on one detector; labels feed the tracker and stabilizer.

### Tracking path (`BallTracker` → `IDStabilizer` → `Pipeline`)

1. **Input per frame:** filtered detections + parallel **table-space centers** (same order). The tracker does **not** read raw video; it may read the **current frame** only to compute **16-bin normalized hue histograms** inside each box (for appearance).
2. **Greedy assignment:** detections are matched to existing **track IDs** by minimizing a **composite cost**: Euclidean distance in **table px**, **Bhattacharyya distance** on hue histograms (lower = more similar), motion consistency (predicted vs measured step), detection confidence, and optional **spatial anchor** terms (EMA of position when the ball is almost still).
3. **Identity lock:** after many frames with very small displacement, a track can **lock** to the nearest detection only (reduces ID swaps when balls are static).
4. **Recovery:** missed frames increment a counter; color-based **re-ID** and **short temporal history** can revive a track after brief occlusion.
5. **Output:** `TrackedObject = (track_id, x_table, y_table, label)` — already in table space.

**`IDStabilizer`** then **smooths label noise**: it buckets recent raw IDs by **spatial slot** and emits a **stable** label per track. Downstream code (`Pipeline`, CSV, drawing) should treat the stabilizer output as the **canonical** `(id, position, label)` for that frame.

### Why this split

- **Detector**: “what” and “where” in the image, with class names.
- **Tracker**: “who” over time, using geometry + appearance, in **one consistent space** (table).
- **Stabilizer**: cheap **consensus** on noisy class IDs without retraining YOLO.
- **Pipeline**: shot detection, cue trajectories, pockets, and overlays — all **table-space** or explicitly mapped for display.

---

## YOLO training runs (`runs/detect/`)

Dataset: Roboflow **ball-cue-detection** v4 (`data/dataset/data.yaml`), three classes: `ball`, `cue`, `cueball`. Metrics below are **final epoch** validation on the **box** task: **P** = precision, **R** = recall, **mAP50** / **mAP50-95** = COCO-style AP.

| Run | Base model | `epochs` | Notes (from `args.yaml`) | Final P | Final R | mAP50 | mAP50-95 |
|-----|------------|----------|---------------------------|---------|---------|-------|----------|
| **train** | YOLOv8n | 50 | `batch` 16, `imgsz` 640 | — | — | — | — |
| **train2** | YOLOv8n | 50 | `batch` 16 | 0.761 | 0.217 | 0.568 | 0.439 |
| **train3** | YOLOv8s | 100 | `batch` 16 | — | — | — | — |
| **train4** | YOLOv8s | 100 | `batch` 4 (default **ball** weights in `YOLODetector`) | 0.897 | 0.833 | 0.860 | 0.706 |
| **train5** | YOLOv8n | 50 | `batch` 8, `rect: true`; default **cue** model path in `YOLODetector` | 0.680 | 0.593 | 0.616 | 0.426 |
| **train6** | resumed from `train6/weights/last.pt` | 100 | `batch` 4, `cache: true`, `resume` set | 0.801 | 0.738 | 0.736 | 0.576 |

- **train** / **train3**: only `args.yaml` is present in this tree (no `results.csv` checked in); metrics are marked **—**.
- **train2**, **train4**, **train5**, **train6**: metrics are taken from the **last row** of each run’s `results.csv` (Ultralytics export).
- **Default code paths:** `yolo_detector.py` uses **`train4/weights/best.pt`** for balls and **`train5/weights/best.pt`** for the cue-stick pass; adjust if you deploy **train6** or another run.

---

## What is implemented today

End-to-end path in `src/main.py` → `core.pipeline.Pipeline`:

1. **Video input** — reads frames from a path set in `main.py` (default under `data/raw/`; that tree is **not** in git—see [Repository layout](#repository-layout)).
2. **Scene-change hint** — frame differencing; large jumps extend tracker “freeze” to reduce bad matches after cuts and clears cue/target trajectory state.
3. **Table normalization** — `preprocessing.table_mapper.TableMapper` maps detection centers into a fixed **1000×500** top-down table space via homography:
   - **Preferred:** automatic corner estimate (edges / Hough / hull).
   - **Fallback:** manual quadrilateral (defaults in `pipeline.py` if auto fails).
4. **Detection** — `detection.yolo_detector.YOLODetector` (Ultralytics YOLO). Inference runs with `draw_boxes=False`; **bounding boxes and labels are drawn by the pipeline** on the display frame. **Weights** (`.pt`) live under `runs/.../weights/` locally; configure `model_path` / `cue_model_path` in code.
5. **Tracking** — `tracking.ball_tracker.BallTracker` runs in **table coordinates** (when `mapped_positions` are passed):
   - Greedy association using distance, **Bhattacharyya distance on 16-bin normalized H hue histograms**, motion, confidence.
   - **Spatial anchors** per track (EMA while nearly static) with extra anchor term in the score; higher anchor weight when static.
   - **Identity lock** after **under 2 px** displacement for **10** consecutive matched frames: nearest-detection only (no greedy swap / color re-ID for that track).
   - Color re-ID, temporal history revive, and **lost-track** buffer with TTL for re-identification across gaps.
6. **ID stabilization** — `tracking.id_stabilizer.IDStabilizer` (majority vote over recent raw IDs per **spatial slot**). Downstream **drawing and CSV logging** use stabilized IDs. Set `IDStabilizer(debug=True)` to log `[ID_STABLE] raw=…, stable=…` when they differ.
7. **Dynamic scale (per frame)** — From **mean ball bbox** size, estimate average ball radius in **table px** and set zoom-invariant quantities: `contact_distance`, `motion_jitter`, `collision_distance`, `pocket_radius` (and derived pocket inner/outer radii, trajectory/prediction limits, contact thresholds). See `Pipeline._update_dynamic_scale_from_detections`.
8. **Shot activity** — Robust motion uses **per-ball step lengths**; when variance of displacements is low, a **global pan** is assumed and **mean flow is subtracted** so camera motion does not dominate. A rolling median of frame motion noise drives **`motion_threshold_adaptive`** (noise × 3, floored by `motion_jitter`).
9. **Cue strike & paths (table space)** — Strike heuristics combine **adaptive speed spike** (current speed vs median baseline × 2, plus minimum threshold), **soft** cue-stick proximity, and **contact** strike. **Target ball** is the **closest object ball to the cue within `contact_distance`** at strike time (not “first ball that moved”), so stop shots still get a target. **Cue path** (cyan): velocity prediction with caps, bad-prediction correction after missed frames, **EMA** smoothing (`cue_smooth_alpha`), and minimum-step filtering.
10. **Pocket hints** — Pocket zones use radii scaled from ball size; UI-oriented events (tune waits in `pipeline.py`).
11. **Outputs** — append-only CSV `outputs/logs/detections.csv` (`frame_id`, `ball_id`, `x`, `y`, `label`) on every 5th pipeline frame; on-screen IDs use **inverse homography** back to image space for labels.

**Not implemented yet** as full products: learned ranking rules, export reports, and a dedicated shot classifier wired from `src/features/shot_detector.py` into `main` / `Pipeline`.

---

## Repository layout

These paths are listed in **`.gitignore`** (not committed): `data/`, `runs/`, `*.pt`, `*.mp4`, `*.avi`, `__pycache__/`, `*.pyc`.

Clone the repo, then **add locally**:

- **Video** under `data/raw/` (or point `VIDEO_PATH` in `main.py` elsewhere).
- **YOLO weights** under `runs/detect/train.../weights/best.pt` (or change `model_path` in `YOLODetector` / `Pipeline` to match your files).

---

## Project structure (source)

```
pool-ranking/
├── outputs/
│   └── logs/                # detections.csv (created at runtime)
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
│   │   ├── table_mapper.py
│   │   ├── table_homography.py
│   │   ├── table_transform.py
│   │   └── scene_detection.py
│   ├── tracking/
│   │   ├── ball_tracker.py
│   │   └── id_stabilizer.py
│   └── utils/
│       └── video_utils.py
├── .gitignore
└── README.md
```

(`data/` and `runs/` are created when you add datasets and training outputs.)

---

## Requirements

- Python 3.10+ recommended  
- **OpenCV** (`cv2`), **NumPy**, **Ultralytics** (`pip install ultralytics`)

PyTorch is pulled in as a dependency of Ultralytics; use a CUDA build if you want GPU inference.

---

## How to run

1. Install weights and video as in [Repository layout](#repository-layout).
2. Ensure `YOLODetector`’s `model_path` (and optional cue stick `cue_model_path` in `yolo_detector.py`) point at existing `.pt` files.
3. Put your video where `VIDEO_PATH` in `src/main.py` expects it, or edit that constant.
4. From the **`src`** directory (so package imports resolve):

```bash
cd src
python main.py
```

Press **q** to quit. Frame skipping is controlled by `PROCESS_FRAME_STRIDE` in `main.py` (default: process every other read frame).

---

## Configuration notes

| Area | Where to change |
|------|------------------|
| YOLO ball / cue weights | `YOLODetector` in `yolo_detector.py` (`model_path`, `cue_model_path`) and/or `Pipeline` construction |
| Manual table corners (fallback) | `pipeline.py` (`set_manual_corners` after failed auto-detect) |
| Warped table debug window | `Pipeline.show_warped_debug = True` |
| Scene-cut sensitivity | `Pipeline.scene_change_threshold` |
| Stabilizer debug prints | `IDStabilizer(debug=True)` in `pipeline.py` |
| Dynamic scale | Derived each frame in `_update_dynamic_scale_from_detections` (`contact_distance`, `motion_jitter`, `pocket_radius`, …) |
| Motion vs noise | `motion_threshold_adaptive`, `motion_noise_history_frames`, `_compute_relative_motions` |
| Cue trajectory | `cue_smooth_alpha`, `cue_trajectory_noise_skip_px` (also scaled from ball radius) |
| Cue strike spike | Adaptive branch in `_update_cue_strike_spike` (median baseline, `motion_jitter`) |

Homography destination size is **1000×500** (`TableMapper.DST_W` / `DST_H`).

---

## Handling real tournament video

The tracker and stabilizer target **stable IDs** across mild viewpoint change and short dropouts. Large scene changes use **frame-diff → freeze**; tune thresholds and manual corners for your camera layout. **Pan-style motion** is partially compensated in shot/moving-ball logic via shared displacement statistics.

---

## Roadmap (from original vision)

- Richer preprocessing (gameplay vs non-game, replays)
- Deeper shot and event detection (wire or replace `features/shot_detector.py`)
- Feature extraction and rule-based or learned **ranking**
- Annotated export video and reports under `outputs/`

---

## Status

**Active development** — detection, table-normalized tracking, ID stabilization, dynamic thresholds, and cue/target trajectory overlays are wired; full ranking and tournament analytics are not.
