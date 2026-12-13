"""Short videos around the pocket where a ball was lost, for a small network to tell a pot from a ball merely
hidden or lost by the tracker.

    python src/training/pocket_clips.py groundtruth/*.json --out data/pocket_clips
    python src/training/pocket_clips.py groundtruth/test/*.json --out data/pocket_clips_test

For every candidate of offline/learn_pots.py (an object-ball segment that ends inside a rack's play), the pocket
nearest to where the ball was lost is cropped from OFFSETS video frames around the loss, each crop SIZE x SIZE,
its side CROP_PART of the table's width in the picture, moved SHIFT of a side toward the table's middle (the ball
comes from the cloth, not from beyond the rail). One .npz per clip: X (candidates, frames, SIZE, SIZE, 3)
uint8, y (1: a truth pot), frame, rack, plus the learn_pots features (F, FEATURES) to train on alongside.
"""
import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from game.pots import nearest_pocket  # noqa: E402
from offline import learn_pots as L  # noqa: E402
from preprocessing.table_mapper import TableMapper  # noqa: E402

OFFSETS = (-20, -10, 0, 10, 20, 30, 45, 60)  # video frames from the last sighting
SIZE = 64
CROP_PART = 0.12
SHIFT = 0.3


def crops(video: str, header: dict, cands: list) -> np.ndarray:
    mapper = TableMapper()
    mapper.set_manual_corners(np.float32(header["corners"]), end_view=header.get("view") == "end")
    corners = np.float32(header["corners"])
    side = int(np.clip(CROP_PART * np.ptp(corners[:, 0]), 40, 200))
    middle = corners.mean(axis=0)
    want = {}  # video frame -> [(candidate, slot, (x, y))]
    for i, c in enumerate(cands):
        px, py = nearest_pocket(*c["pos"])[1]
        at = np.float32(mapper.inverse_map_point(px, py))
        to_mid = middle - at
        at = at + SHIFT * side * to_mid / max(1.0, float(np.hypot(*to_mid)))
        for j, off in enumerate(OFFSETS):
            want.setdefault(max(1, c["frame"] + off), []).append((i, j, at))
    X = np.zeros((len(cands), len(OFFSETS), SIZE, SIZE, 3), np.uint8)
    cap = cv2.VideoCapture(video)
    n, last = 0, max(want) if want else 0
    while n < last:
        ok, img = cap.read()
        n += 1
        if not ok:
            break
        if n not in want:
            continue
        h, w = img.shape[:2]
        padded = cv2.copyMakeBorder(img, side, side, side, side, cv2.BORDER_CONSTANT)
        for i, j, (x, y) in want[n]:
            x0, y0 = int(x) - side // 2 + side, int(y) - side // 2 + side
            X[i, j] = cv2.resize(padded[y0:y0 + side, x0:x0 + side], (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    return X


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("truth", nargs="+")
    a.add_argument("--out", required=True)
    args = a.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for p in args.truth:
        name = os.path.splitext(os.path.basename(p))[0]
        dst = os.path.join(args.out, name + ".npz")
        video = os.path.join("data", "raw", name + ".mp4")
        if os.path.exists(dst) or not os.path.exists(video):
            continue
        truth, header, frames, racks, cands = L.clip_data(p)
        if not cands:
            continue
        X = crops(video, header, cands)
        np.savez_compressed(dst, X=X, y=np.array([c["y"] for c in cands]), frame=np.array([c["frame"] for c in cands]),
                            rack=np.array([c["rack"] for c in cands]), F=L.matrix(cands))
        print(name, len(cands), "candidates,", int(sum(c["y"] for c in cands)), "positive")


if __name__ == "__main__":
    main()
