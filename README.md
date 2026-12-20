# Pool Match Analytics | Computer Vision & Sports Analytics

Track every ball, count pots on the break and identify rack winners from fixed-camera pool videos. The demo shows how balls per visit and the percentage of shots that pocket a ball translate into an experimental A–H player grade.

[![Watch the full demo of ball tracking and top-down replay](docs/images/tracking.gif)](docs/demo.md)

<p align="center">
  <a href="docs/demo.md"><strong>▶ Watch Full Demo</strong></a>
</p>

## Key Results

[![tests](https://github.com/nguyenphucbach/pool_ranking/actions/workflows/tests.yml/badge.svg)](https://github.com/nguyenphucbach/pool_ranking/actions/workflows/tests.yml)

The demo shows a later local run on the same 10 development clips. It identified **15/16 rack winners**, counted **18/25 breaks** exactly and reached **0.838 micro F1** for pots in play. The table below records the earlier run for comparison.

### Interim results

The local development build was evaluated on 10 fixed-camera clips. Both runs used the same saved ball detections. We reviewed errors on these clips during development, so these results still need validation on independent videos. The changes are not yet on `main`.

| Metric | Before | Latest local run |
|---|---:|---:|
| Correct rack winner (scoreboard side A or B) | 6/16 (37.5%) | **15/16 (93.75%)** |
| Exact object-ball count on the break | 9/25 (36%) | **15/25 (60%)** |
| Exact counts both on the break and in play | 8/26 (30.8%) | **11/26 (42.3%)** |
| Pot detection in play, micro F1 | 0.828 | **0.832** |

Of the 16 racks with a labeled winner, the latest run left one unresolved and assigned none to the wrong side. This check does not measure OCR accuracy for player names. For 147 labeled pots in play, recall was 81.0% and precision was 85.6%. All 277 local unit tests passed.

The current SQLite database contains **833 matches**, 13,117 racks, 105,342 pots and 152,356 shots. It has a recorded winner for 5,261 racks (40.1% coverage). The database has not been reprocessed with the latest changes.

**Throughput:** The scheduled pipeline runs five videos at once on an RTX 5060 laptop GPU (8 GB).

## Technical Architecture

Rate amateur pool (billiards) players from the match videos their clubs already post. The system finds fixed-camera matches on YouTube and Facebook, detects and tracks every ball, works out each rack, pot, shot and foul, reads the scoreboard for the players and the score, and keeps every player's numbers in SQLite, with Elo ratings and a comparison of the Vietnamese amateur ranks (A best ... K).

**Stack:** Python, YOLOv8 (Ultralytics) on PyTorch/CUDA, OpenCV (homography, color), EasyOCR, SQLite, yt-dlp, Playwright, pytest.

## Methodology

**How it works, in short:** YOLO finds the balls and the cue stick in each frame; the four table corners (found from the picture) give a homography to a fixed top-down table; a tracker keeps one id per ball; a second pass over the whole recording links the tracks into one chain per ball, finds each break and re-rack, and calls a ball potted when its chain ends before the rack does.

![A saved match replayed in 2D, shot by shot](docs/images/replay.jpg)

**What separates grades H and G?** The demo compares each player's numbers with fixed thresholds. The H example averages **0.73 balls per visit** and pockets a ball on **42.1%** of non-break shots. The G example reaches **0.98** and **50.0%**. Both measures exclude balls pocketed on the break. The prototype assigns a grade only when both measures agree, independently of the opponent's rating or the match result.

## Installation

### Quick start

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate     macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python src/main.py --video data/raw/pool.mp4
```

Run from the project root (weights and output paths are relative to it).

1. The first frame shows **CLICK 4 TABLE CORNERS**: click the four corners of the playing surface (any order).
2. The video then plays with overlays. Keys: `space` pause, `a`/`d` or arrow keys seek 5 s, `q` quit.

Options:

| Flag | Default | Meaning |
|------|---------|---------|
| `--video` | `data/raw/pool.mp4` | Input video |
| `--model` | `runs/detect/train6/weights/best.pt` | YOLO weights |
| `--stride` | `2` | Process 1 of every N frames |
| `--scale` | `0.8` | Display window scale |
| `--view` | `end` | Camera position: `end` = behind a short rail (long rails run into the image), `side` = side/broadcast view. Wrong value puts the side pockets on the wrong rails. |

With `make`: `make install`, `make run VIDEO=path/to/video.mp4`, `make check`.

### Tests

```bash
pip install -r requirements-dev.txt
python -m pytest
```

Unit tests in `tests/` cover the `game/` modules, the table mapper, the tracker and the offline analysis (racks, chains, pots, scoreboard, crawl queue, stats) with small synthetic inputs: no model or video needed, about 20 seconds. GitHub Actions runs them on every push.

### Offline: record once, score against ground truth

The goal is an exact result per rack, not a live number, so a video can be analyzed after the fact. Recording runs YOLO over the whole video once (slow, headless) and saves what each processed frame saw; scoring then takes seconds and can be rerun after every change.

```bash
python src/offline/record.py --video data/raw/pool.mp4 --corners "479,285 867,280 1031,626 249,618"
python src/offline/analyze.py --record outputs/records/pool.jsonl --truth groundtruth/pool.json --balls 10
python src/offline/score.py --truth groundtruth/pool.json --record outputs/records/pool.jsonl   # the live count
```

- `record.py` writes `outputs/records/<video>.jsonl`: per processed frame, the filtered detections (table px, image box, LAB color), the balls dropped only for sitting within the margin of the table edge (pocket jaws, rails), tracker output, cue sticks, shot state, the live count and log events, and on every 4th line the people in view (COCO `yolov8n.pt`) with their shirt's color (for telling the players apart later). `--corners` are the 4 table corners in image px (same as clicking them). YOLO runs on 8 frames at a time, on the GPU when torch has CUDA: an 8-minute 60 fps clip takes about 4.5 minutes on an RTX 5060 laptop (about 20 on its CPU). Frames from another camera (a broadcast cutting to an overhead view) or a full-screen graphic are skipped: a frame counts as the main camera when most of its thumbnail matches the median picture of 60 frames spread over the video (players in front still match 0.8 and up, other cameras under 0.5).
- `analyze.py` finds each rack's pots with hindsight. Its thresholds count video frames, not seconds: tuned on 30 and 60 fps videos alike, they work on both (rescaling them to either rate broke the other).
  - *Racks*: a break is a packed cluster of object balls (YOLO separates only some balls of a tight rack) held for a moment, then at least 4 object balls seen away from it within a second (a rack close to the camera may show all its balls, so many balls seen is not enough). A broadcast that cuts to another camera for the break counts too: racked right before the cut, spread right after. A video starting while the balls are racked has no rack before the first break (a stretch before it with nothing potted is dropped).
  - *Balls*: the tracker keeps one id per ball while it can follow it, so each id gives a *segment* with a steady median color (split where the id jumps, or moves onto a ball of another color). Segments are linked into one *chain* per ball: the balls are the segments alive just after the break; a later segment continues the ball lost moments ago right where it starts (a little further on right after a collision, when the tracker swaps ids), or its own id carrying on (also after the ball was hidden for up to a second, from no further than it can roll), whichever is closest in color and place; else the free ball of the closest color. Two look-alike balls seen at the same time are never one chain; a few frames of noise do not bring back a ball gone for seconds; a steady unknown ball in the first minute is one that was hidden when the balls were taken. A segment ends at its last real detection (the tracker keeps guessing a while after, e.g. through a camera cut).
  - *Rack end*: balls only leave during a rack and come back while re-racking, so the moment the table held the fewest balls (most seen at once within 5 s, fit as falling then rising) marks the re-rack; it starts where balls gone for a while come back near that moment. If the camera cut away and came back to the next rack already racked, the rack ends where it cut away.
  - *Pots*: a ball is potted when its chain ends before the rack ends, at its last sighting (kept alive while it hangs in a pocket jaw; not in the last 300 frames of a video that ends mid-rack). A ball put back while re-racking, even next to its pocket, does not count as still in play. A ball potted within 300 video frames of the break is the break's result (`on_break`), counted apart from pots in play; given the balls in a full rack (`--balls 9` for 9-ball, 10 for 10-ball), balls never seen after the break (a break shown from another camera) count as potted on the break.
- `groundtruth/<video>.json` is counted by eye: per rack, the break, the re-rack, and each pot with the last frame the ball is seen and the first frame it is gone. In local events the opponent may waive an easy last ball, so a rack can end with the 10 still on the table.
- `score.py` reports per rack the pots in play found, missed and false, the balls potted on the break (ground truth marks them `on_break`), whether both counts are exact, and whether each rack start was found. Run directly, it scores the live pipeline's count.

### One command: video to saved stats

```bash
python src/offline/run.py --url "https://www.youtube.com/watch?v=..." --game 9ball --start 10:00 --end 18:00
python src/offline/run.py --video data/raw/pool12.mp4 --start 10:00 --end 18:00 --corners "598,408 1038,408 1212,893 403,893"
```

- Downloads with `yt-dlp` (best mp4 up to 1080p, no audio) into `data/raw/`, or takes a local file. With `--start` / `--end` only that part is downloaded.
- For a local file, `--start` / `--end` cut with `ffmpeg` without re-encoding (a second or two for 8 minutes; the cut snaps to the keyframe before `--start`). Needs `ffmpeg` on PATH.
- Without `--corners`, the table's corners are found from the picture (`preprocessing/table_finder.py`); a frame with the table outlined is saved in `outputs/corners/` to check. `--click` shows a frame to click the 4 corners instead. The corners are printed for next time.
- Without `--score-boxes`, the scoreboard is read with EasyOCR (`board.py`): it is looked for around its "RACE TO n"; the two score boxes are digits of the same size in a column or a row, never above n and changing rarely (unlike a shot clock); the names are the steady text nearest each score, and are the players when `--players` is not given (A: the top or left score). The found boxes are printed for next time. Names read may have a wrong accent or letter. Ranks written in a downloaded video's title ("A (G) - B (H)") go to the player whose board name is most like the name before them.
- `--score-boxes`: the scoreboard's score digits of player A then B (same order as `--players`), when the board is not found or found wrong. Each rack's winner is the player whose score changes (`scoreboard.py`): the digits' shape (ink vs background, so a see-through board and people walking behind it do not count) is compared before and after each moment, on main-camera frames only, leaving out moments where both boxes change at once (a replay or a graphic hiding the board). Changes go to the racks in order, so a board updating after the next break still credits the right rack. This works however the rack ended (last ball potted, waived or conceded) and whoever breaks.
- The board also checks the racks found: a score change that no rack found ends at, and that reads as one score going up by one (not the board appearing or hidden), is a rack the analysis missed. `run.py` prints them and saves their count as `matches.racks_missed`; `roster.py` says how many matches have some. On the training clips it finds none; on the first crawled match it found the 2 racks that were missed.
- With the score boxes, each pot in play also gets who potted it (`players.py`). By default a rack's pots are its winner's (a rack is mostly one player's run, and the winner shoots its last pots); a rack without a known winner gets none. The players' seats can do better where turns are traded: the two spots behind the far end of the table taken by turns, the empty seat's owner shooting. Seats are used only when they call the winner of every won rack right (at least 2): a camera that shows other seats, or none, is caught that way.
- Records (reusing a recording of the same video and corners; `--rerecord` to redo), analyzes, and saves to `data/stats.db` (SQLite): `matches` (source, title, players, their ranks from the title, where the clip starts), `racks` (break and end frames, winner) and `pots` (frame, seconds into the source video, color, `on_break`, `by`). Analyzing the same clip again replaces it. Who potted each ball is not known yet.

### Many videos: find them, then analyze them

```bash
python src/offline/discover.py            # search YouTube; fixed-camera pool matches become "candidate" in data/stats.db
python src/offline/crawl.py --limit 1     # run.py on the next candidate; then "analyzed" or "failed"
```

- `crawl.py --jobs 5` (the default) analyzes 5 videos at once on one 8 GB laptop GPU. Candidates go in this order: titles that give the players' ranks first, then the others, pro events last; within each, channels whose videos were analyzed more often than they failed go first. `--first TEXT` puts the videos whose address has TEXT before all others (default `facebook.com`; `""` for none).
- `crawl.py` runs `run.py --url` on each candidate in a process of its own (one failure does not stop the others), with `--game` when the title says 9 or 10 ball. Its output goes to `outputs/logs/crawl/<id>.log`; a failed video keeps the error's last line as its `reason`.
- Recording takes about as long as the video, or less (a 43-minute match took about 40 minutes in all).
- `crawl.py --until 07:00` starts no new video after 7 in the morning. Before anything it checks that torch and EasyOCR load; three videos failing in a row are put back in the queue and the run stops (the machine, not the videos). The machine is kept from sleeping while it runs (a closed laptop lid may still sleep, as its power settings say).
- Twice a day: `python src/offline/nightly.py` runs `discover.py` (and `facebook.py` with Firefox cookies) then `crawl.py`, which goes on until the queue is empty or it is stopped (`--until HH:MM` to stop starting new videos then); a start while a crawl is still running does nothing. Logs go to `outputs/logs/nightly/<date>.log`. Windows Task Scheduler starts it at 00:00 and 12:00 (a second trigger is added in Task Scheduler), e.g.:

  ```powershell
  schtasks /Create /TN "pool-ranking nightly" /SC DAILY /ST 00:00 /TR "'<project>\.venv\Scripts\python.exe' '<project>\src\offline\nightly.py' --cookies-from-browser firefox"
  ```

- After many downloads in a row YouTube asks to "sign in to confirm you're not a bot". `--cookies-from-browser firefox` (on `nightly.py`, `crawl.py` or `run.py`) downloads with the cookies of a Firefox signed in to YouTube. Chrome's and Edge's cookies cannot be read (they are encrypted to the browser since 2024). Close Firefox before the run: while it is open, new cookies are not yet in the file yt-dlp reads. Signed in, YouTube gives video formats only once its JavaScript challenges are solved: that needs Node on PATH and `yt-dlp-ejs` (in requirements.txt).

- Facebook: most matches of ranked (A–K) amateur players are posted on club pages, not YouTube. `facebook.py` scrolls the Videos and Live tabs of the pages in `data/facebook_pages.txt` (one URL per line) in a headless Chromium signed in with Firefox's Facebook cookies, and appends the new long-video links (not reels) to `data/facebook_links.txt`; `discover.py --urls-file data/facebook_links.txt --cookies-from-browser firefox` then checks them like search results (a given link is judged only by its length and its frames, not its title). `nightly.py` does both when `data/facebook_pages.txt` exists. Needs `playwright install chromium` once.

## Evaluation & Limitations

The A–H grading prototype shown in the demo is a local experiment. It assigned grades to 54 of 100 profiles, and 19 of those 54 matched the labels in video titles. The other 46 profiles remained ungraded. Title labels are unverified, and the system cannot reliably distinguish a safety from a missed shot.

### Earlier benchmarks on `main` (35 tuning clips and 15 test clips)

These historical measurements used a different clip set from the interim results above. The following commands rerun pot evaluation with the recordings available locally.

```bash
python src/offline/evaluate.py                          # test clips: groundtruth/test/*.json
python src/offline/evaluate.py --truth-dir groundtruth  # the tuning clips
```

- Each 10-minute clip of `groundtruth/` is counted by eye (racks, each pot's frame); its recording is `outputs/records/<clip>.jsonl`, so a change to `analyze.py` is scored in seconds without downloading anything.
- Pot F1 (pots in play, matched as `score.py` does, every predicted pot counted): 0.88 on the 35 tuning clips (recall 88%, precision 88%), 0.71 on the test clips (recall 65%, precision 80%). Much of the gap is balls YOLO misses (small, far or hidden) on cameras unlike its training set.
- `learn_pots.py` and `src/training/` try learned pot deciders (features of each lost ball; a small network watching the pocket) and self-training YOLO on sure detections of the tuning clips. These are experiments: `analyze.py` does not use them.

### Each player over all matches

```bash
python src/offline/roster.py --csv outputs/players.csv
```

- One row per player: matches, racks played and won, innings, shots, pots in play, misses, fouls, pots per inning, and the rank most often seen. Names read off different boards are matched on a key without accents, case or brackets ("HUY C3oo (G)" = "HUY C300"), and nearly equal keys are one player. Two players with the same name are counted as one.

- `stats.py`: per player, break success, run-outs, balls per inning and more beyond won and lost racks.
- `elo.py`: Elo ratings from rack winners, and how well they foretell matches not yet seen.
- `rank_stats.py`: whether the ranks (A best ... K) play differently, per player, with tests of whether the differences are more than chance.
- `replay.py --video <id>`: a saved match as a 2D replay from above in one HTML file (play, step shot by shot or rack by rack, link to that moment of the video).

## What you see

| Overlay | Meaning |
|---------|---------|
| Green quad | Table area you clicked |
| Box per ball | Tracked balls (a still ball briefly missed by YOLO keeps its box). White = cue ball, green = object ball; gray = ball not moving during a shot |
| Thick green box | Active cue stick (closest to the cue ball) |
| ID label | Shown only on moving balls (`CUE n` for the cue ball) |
| Yellow line | Cue ball path in the current shot |
| Red line | Target ball path (closest ball to the cue ball at strike time) |
| `SHOT: IDLE/ACTIVE` | Shot state |
| `CUE STRIKE` | Strike just detected |
| Top right | `On table` (cue included) + `Potted` always add up to 11 (10-ball). `Seen` = balls counted in the image; the text turns red when it has disagreed with `On table` for ~1 s (also logged as `[MISMATCH]` / `[MATCH]`) |
| Row of dots | One per learned ball, in its own color; hollow and crossed out = not on the table |

Every 5th processed frame is appended to `outputs/logs/detections.csv` as `frame_id, ball_id, x, y, label` (table coordinates, 1000x500).

## How it works

```
frame ─► YOLODetector ─► filter + map to table (TableMapper) ─► BallTracker ─► game logic ─► overlay / CSV
```

- **Coordinates.** Detection happens in image pixels. Ball centers are mapped through a homography (from your 4 clicks) into a fixed **1000x500 table space** whose long side is always the table's long side (`--view` says which image rails are the long ones); all tracking and game logic run there, and points are mapped back only for drawing.
- **Detection** (`detection/yolo_detector.py`). One YOLOv8 model with 3 classes: `ball`, `cue` (stick), `cueball`. Inference on the full frame at `imgsz` 960. The pipeline keeps balls with confidence ≥ 0.5, box size 8–60 px, and center inside the table.
- **Tracking** (`tracking/ball_tracker.py`). Greedy matching on a cost of distance, hue-histogram difference (Bhattacharyya), motion prediction error, distance to a static anchor, and confidence. Balls that stay still for 10 frames are *identity-locked* (nearest detection only). Lost balls can be revived by color (recent history) or by position + color (lost buffer). A still ball missed for up to 3 frames is still reported (`coast_frames`). After a scene cut the tracker freezes re-ID for 15 frames.
- **Game logic** (`game/`, wired together in `core/pipeline.py`):
  - *Scale*: thresholds are derived each frame from the mean ball radius in table px, so zoom does not matter.
  - *Shot state*: IDLE→ACTIVE when the fastest ball exceeds an adaptive noise threshold; camera pans are removed by subtracting the mean flow when all balls move alike; ACTIVE→IDLE after 15 still frames.
  - *Cue strike*: cue ball speed spike, or active stick touching/near the cue ball with a small nudge.
  - *Target ball*: closest object ball to the cue ball at strike time.
  - *Pots*: a ball lingering deep in a pocket zone; or vanishing while rolling toward a pocket within ~12 ball radii of it (fast balls blur out before the pocket); or vanishing near a pocket during a shot when its spot shows bare cloth 8-31 frames later and no new ball has appeared meanwhile (a ball next to a pocket can drop between two processed frames, never seen moving). Undone if it reappears at the same spot within 3 s.
  - *Ball count* (`game/count.py`, 10-ball): on table (cue included) + potted = 11, always (`BallCount(total=...)` in `Pipeline`). Pots come from the rules above; when no shot is running and the balls seen or hidden hold steady for ~1.3 s but disagree with 11 - potted, potted is corrected: more balls means a false pot (always fixed); fewer balls means a missed pot, fixed in the first steady stretch after a shot (balls leave the table only in a shot, so two touching balls seen as one between shots do not count as a pot), or at any steady moment once a ball known by its color has gone without a confirmed pot. A hidden ball counts while its last spot is covered (a player or cue in front of the camera) and stops once that spot shows bare cloth again (`game/cloth.py`).
  - *Ball identity* (`game/identity.py`): each ball of the set has its own color. Once the table is still with every ball detected and none hidden, one color per ball is learned (relearned after a new rack; a ball missed then is added later). Every frame each detection is matched to one ball (color, plus a preference for the ball's own last spot so similar colors do not swap). A ball stays on the table while matched recently or while its last spot is covered (hidden, or merged with a touching ball); it is gone after a confirmed pot, a bare spot (checked on the middle of the ball, so it works next to a rail), another ball matched on its spot since, or a pocket mouth (at once if it was rolling, after ~10 s unseen if it sat still). This count is the `Seen` number and feeds the recount.
  - *New rack*: all object balls (at least 6 seen) still and packed together for 15 frames resets pot counts.
  - *Scene cut*: large frame difference resets cue, target, occlusion and shot state.

## Project layout

```
pool-ranking/
├── src/
│   ├── main.py                     # CLI, video loop, keys
│   ├── core/pipeline.py            # per-frame orchestration (calls the game/ modules in order)
│   ├── game/
│   │   ├── scale.py                # ball-size-derived thresholds
│   │   ├── labels.py               # class-name helpers
│   │   ├── cue.py                  # cue stick, cue ball path, strike detection
│   │   ├── motion.py               # per-ball step and velocity
│   │   ├── pots.py                 # occlusion / pocket-zone pots, undo, ball count
│   │   ├── cloth.py                # bare-cloth check (hidden vs gone)
│   │   ├── count.py                # 10-ball count: on table + potted = 11
│   │   ├── identity.py             # which ball is which, by color
│   │   ├── rack.py                 # new rack detection
│   │   ├── shot.py                 # shot state machine (IDLE / ACTIVE)
│   │   ├── target.py               # target ball after a strike
│   │   └── overlay.py              # drawing only
│   ├── offline/
│   │   ├── record.py               # pass 1: record a whole video (headless)
│   │   ├── analyze.py              # pass 2: racks and pots with hindsight
│   │   ├── score.py                # score racks and pots against ground truth
│   │   ├── store.py                # matches, racks and pots in SQLite
│   │   ├── scoreboard.py           # rack winners from the broadcast's score boxes
│   │   ├── players.py              # who potted each ball: the rack winner, or seats when they check out
│   │   ├── board.py                # read the scoreboard: score boxes, names (OCR)
│   │   ├── shots.py                # shots, innings, misses and fouls of each rack
│   │   ├── discover.py             # find fixed-camera matches on YouTube (or given links)
│   │   ├── facebook.py             # collect video links from Facebook club pages
│   │   ├── crawl.py                # run.py on every video discover.py queued
│   │   ├── nightly.py              # discover, then crawl (Task Scheduler, twice a day)
│   │   ├── evaluate.py             # pot F1 over hand-counted clips
│   │   ├── learn_pots.py           # a learned pot decider (experiment)
│   │   ├── roster.py               # each player's numbers over all matches
│   │   ├── stats.py                # per-player skill numbers
│   │   ├── elo.py                  # Elo ratings from rack winners
│   │   ├── rank_stats.py           # do the ranks A..K play differently?
│   │   ├── replay.py               # a saved match's 2D replay (HTML)
│   │   └── run.py                  # one command: download, cut, record, analyze, save
│   ├── training/                   # pocket clips + pocket net, YOLO pseudo-labels (experiments)
│   ├── detection/yolo_detector.py  # YOLO wrapper
│   ├── preprocessing/
│   │   ├── table_mapper.py         # homography image <-> table
│   │   └── table_finder.py         # the table's corners from the picture
│   └── tracking/
│       └── ball_tracker.py         # ID assignment
├── runs/detect/train6/weights/best.pt  # default model (only weights file in git)
├── groundtruth/                    # hand-counted racks and pots per clip (test/: evaluation clips)
├── tests/                          # pytest unit tests
├── requirements.txt
├── requirements-dev.txt            # + pytest
├── pytest.ini
└── Makefile
```

Not in git (kept locally, see `.gitignore`): `data/` (videos in `data/raw/`, training set in `data/dataset/`), `frames/`, `outputs/`, other training runs under `runs/`, and other `.pt` files.

## Training data and runs

Dataset: Roboflow [ball-cue-detection v4](https://universe.roboflow.com/bachs-workspace-zkcgg/ball-cue-detection/dataset/4) (CC BY 4.0), classes `ball`, `cue`, `cueball`. Download it into `data/dataset/` to retrain.

Final-epoch validation metrics (box):

| Run | Base | Epochs | Notes | P | R | mAP50 | mAP50-95 |
|-----|------|--------|-------|---|---|-------|----------|
| train2 | YOLOv8n | 50 | batch 16 | 0.761 | 0.217 | 0.568 | 0.439 |
| train4 | YOLOv8s | 100 | batch 4 | 0.897 | 0.833 | 0.860 | 0.706 |
| train5 | YOLOv8n | 50 | batch 8, rect | 0.680 | 0.593 | 0.616 | 0.426 |
| **train6** (default) | resumed | 100 | batch 4, cache | 0.801 | 0.738 | 0.736 | 0.576 |

train4 has the best metrics; try it with `--model runs/detect/train4/weights/best.pt` if you have that file locally.

## Tuning

Thresholds are attributes set in each class's `__init__`: `Pipeline` (detection filter, scene cut), the `game/` classes (one per feature) and `BallTracker`. Distances that scale with zoom live in `TableScale`. Useful ones:

| What | Where |
|------|-------|
| Detection filter | `Pipeline.detection_min_confidence`, `detection_box_min/max`, `table_margin` |
| Scene-cut sensitivity | `Pipeline.scene_change_threshold` |
| Shot start/stop | `ShotStateMachine.start_scale`, `stop_scale`, `still_end_frames` |
| Pot detection | `PotDetector.occlusion_min_frames`, `candidate_min_frames`, `undo_window_frames` |
| Strike detection | `StrikeDetector.min_speed_px`, `rest_speed_max`, `contact_threshold` |
| Warped table window | `Pipeline.show_warped_debug = True` |
| YOLO inference | `YOLODetector(conf_threshold, imgsz, inference_scale, device)` |

## Roadmap

- Shot features (pot success, cue ball position after the shot, speed)
- Better ball detection on unfamiliar cameras (more labelled clips from more clubs)
- Who shot each inning, from the players' seats
- Certify a player's rank from their numbers
- Annotated video export and match reports
- End-to-end test on a short annotated clip
