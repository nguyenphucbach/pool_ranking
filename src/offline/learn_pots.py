"""A learned pot decider: every moment an object ball is lost is a candidate, a model trained on hand-counted
clips says which ones are pots.

    python src/offline/learn_pots.py --cv                 # leave-one-clip-out on groundtruth/*.json
    python src/offline/learn_pots.py --train MODEL        # train on groundtruth/*.json, save the model
    python src/offline/learn_pots.py --test MODEL         # score the saved model on groundtruth/test/*.json
    python src/offline/learn_pots.py --probs data/pocket_clips [--truth-dir groundtruth]
                                                          # score the pocket network's probabilities (its .npz)

The racks (breaks, ends) still come from analyze.py; only the pots in play are decided here. A candidate is the end
of a tracker segment (a ball lost: potted, hidden, or its id moved), with what happened around it:
where it was lost, how soon and how close a ball of its color was seen again, how many balls the table showed
before and after, whether analyze.py's own chains call it a pot. Candidates within POT_TOL frames of a truth pot
(seen - POT_TOL .. gone + POT_TOL) are its positives.
"""
import argparse
import glob
import json
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from game.identity import color_distance  # noqa: E402
from game.pots import nearest_pocket  # noqa: E402
from offline import analyze as A  # noqa: E402
from offline.score import load_record, score  # noqa: E402

RECORDS = os.path.join("outputs", "records")
POT_TOL = 30  # video frames, as score.py
SOON = 600  # video frames: how far after a loss to look for the ball again
NMS_FRAMES = 45  # video frames: positive candidates this close in time and ...
NMS_PX = 3 * A.SAME_SPOT  # ... place are one pot
FEATURES = ["pocket_px", "back_gap", "back_px", "back_color", "same_color_later", "before_max", "after_max",
            "drop", "seg_n", "seg_frames", "speed", "edge_more", "to_end", "alive", "rule_pot", "fps"]


def _count_max(f: np.ndarray, n: np.ndarray, lo: int, hi: int) -> float:
    m = (f >= lo) & (f < hi)
    return float(n[m].max()) if m.any() else -1.0


def candidates(frames: list, racks: list, fps: float) -> list:
    """[{"frame", "pos", "rack", <FEATURES>}] for every object-ball segment that ends inside a rack's play."""
    f = np.array([fr["f"] for fr in frames])
    n = np.array([sum(1 for b in fr["balls"] if b[6] != "cueball") for fr in frames], float)
    out = []
    for k, r in enumerate(racks):
        start = (r["break"] + A.SETTLE) if r["break"] is not None else r["start"]
        end = r["end"]
        segs = A.segments(frames, r["start"], end + 1)
        balls = A.chains(segs, start)
        rule = {round(p["frame"]) for p in r["pots"] if not p["on_break"]}
        edges = [fr for fr in frames if r["start"] <= fr["f"] < end and fr.get("edge")]
        obj = [s for s in segs if not s["cue"]]
        for s in obj:
            if s["t1"] < start or s["t1"] >= end - A.END_MARGIN:
                continue
            later = [x for x in obj if s["t1"] < x["t0"] <= s["t1"] + SOON]
            near = [x for x in later if np.hypot(x["p0"][0] - s["p1"][0], x["p0"][1] - s["p1"][1]) <= A.CONTINUE_PX]
            back = min(near, key=lambda x: x["t0"]) if near else None
            same = [color_distance(x["color"], s["color"]) for x in obj if x["t0"] > s["t1"] and x["t0"] <= end]
            last = A._still_at_edge(s, edges)
            dur = max(1, s["t1"] - s["t0"])
            alive = sum(1 for c in balls if not c[0]["cue"] and c[0]["t0"] <= s["t1"] <= c[-1]["t1"])
            before = _count_max(f, n, s["t1"] - 300, s["t1"])
            after = _count_max(f, n, s["t1"] + 60, s["t1"] + 600)
            out.append({
                "frame": last, "pos": s["p1"], "rack": k,
                "pocket_px": nearest_pocket(*s["p1"])[0],
                "back_gap": (back["t0"] - s["t1"]) if back else SOON * 2,
                "back_px": np.hypot(back["p0"][0] - s["p1"][0], back["p0"][1] - s["p1"][1]) if back else 999.0,
                "back_color": color_distance(back["color"], s["color"]) if back else 999.0,
                "same_color_later": min(same) if same else 999.0,
                "before_max": before, "after_max": after, "drop": before - after,
                "seg_n": s["n"], "seg_frames": dur,
                "speed": np.hypot(s["p1"][0] - s["p0"][0], s["p1"][1] - s["p0"][1]) / dur,
                "edge_more": last - s["t1"], "to_end": end - s["t1"], "alive": alive,
                "rule_pot": float(any(abs(last - x) <= 2 for x in rule)), "fps": fps,
            })
    return out


def label(cands: list, truth: dict) -> None:
    """Adds "y": 1 where a candidate falls in a truth pot's window."""
    wins = [(q["seen"] - POT_TOL, q["gone"] + POT_TOL) for r in truth["racks"] for q in r["pots"]
            if not q.get("on_break")]
    for c in cands:
        c["y"] = int(any(lo <= c["frame"] <= hi for lo, hi in wins))


def clip_data(truth_path: str) -> tuple:
    """(truth, header, frames, racks, candidates) of one hand-counted clip."""
    with open(truth_path, encoding="utf-8") as fh:
        truth = json.load(fh)
    name = os.path.splitext(os.path.basename(truth_path))[0]
    header, frames = load_record(os.path.join(RECORDS, name + ".jsonl"))
    fps = header.get("fps") or 30.0
    racks = A.analyze(frames, truth["total_balls"] - 1, fps)
    cands = candidates(frames, racks, fps)
    label(cands, truth)
    return truth, header, frames, racks, cands


def matrix(cands: list) -> np.ndarray:
    return np.array([[c[k] for k in FEATURES] for c in cands], float).reshape(-1, len(FEATURES))


def pick(cands: list, prob: np.ndarray, threshold: float) -> list:
    """Frames of the pots: positive candidates, the likeliest first, one per NMS window."""
    chosen = []
    for i in np.argsort(-prob):
        if prob[i] < threshold:
            break
        c = cands[i]
        if any(abs(c["frame"] - d["frame"]) <= NMS_FRAMES and np.hypot(c["pos"][0] - d["pos"][0],
               c["pos"][1] - d["pos"][1]) <= NMS_PX for d in chosen):
            continue
        chosen.append(c)
    return sorted(chosen, key=lambda c: c["frame"])


def predictions(racks: list, pots: list) -> dict:
    return {"rack_starts": [r["break"] for r in racks if r["break"] is not None],
            "pots": [c["frame"] for c in pots],
            "break_pots": [p["frame"] for r in racks for p in r["pots"] if p["on_break"]]}


def fit(X: np.ndarray, y: np.ndarray):
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                          min_samples_leaf=10, class_weight="balanced", random_state=0).fit(X, y)


def counts(truth: dict, racks: list, pots: list) -> tuple:
    """(truth, predicted, found) pots in play, as evaluate.py counts them."""
    rows = score(truth, predictions(racks, pots))["racks"]
    return sum(x["truth"] for x in rows), sum(x["predicted"] for x in rows), sum(x["found"] for x in rows)


def report(rows: list, title: str) -> None:
    t, p, f = (sum(r[k] for r in rows) for k in (1, 2, 3))
    print(f"{title}: {len(rows)} clips, {t} pots: recall {f / t:.0%}, precision {f / max(p, 1):.0%}, "
          f"F1 {2 * f / max(t + p, 1):.2f}")


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("--truth-dir", default="groundtruth")
    a.add_argument("--cv", action="store_true")
    a.add_argument("--train", metavar="MODEL")
    a.add_argument("--test", metavar="MODEL")
    a.add_argument("--threshold", type=float, default=0.5)
    a.add_argument("--probs", metavar="DIR", help="score the probabilities saved in DIR/<clip>.npz")
    args = a.parse_args()
    if args.probs:
        data = []
        for p in sorted(glob.glob(os.path.join(args.truth_dir, "*.json"))):
            npz = os.path.join(args.probs, os.path.splitext(os.path.basename(p))[0] + ".npz")
            if os.path.exists(npz) and "prob" in np.load(npz):
                truth, _, _, racks, cands = clip_data(p)
                data.append((p, truth, racks, cands, np.load(npz)["prob"]))
        for th in (0.5, 0.7, 0.8, 0.9, 0.95):
            rows = [(p, *counts(truth, racks, pick(cands, prob, th))) for p, truth, racks, cands, prob in data]
            report(rows, f"pocket network, threshold {th}")
        return
    if args.test:
        with open(args.test, "rb") as fh:
            model = pickle.load(fh)
        rows = []
        for p in sorted(glob.glob(os.path.join("groundtruth", "test", "*.json"))):
            truth, _, _, racks, cands = clip_data(p)
            pots = pick(cands, model.predict_proba(matrix(cands))[:, 1] if cands else np.array([]), args.threshold)
            rows.append((os.path.basename(p), *counts(truth, racks, pots)))
            print(*rows[-1])
        report(rows, "test, learned")
        return
    data = {p: clip_data(p) for p in sorted(glob.glob(os.path.join(args.truth_dir, "*.json")))}
    print(f"{len(data)} clips, {sum(len(d[4]) for d in data.values())} candidates, "
          f"{sum(c['y'] for d in data.values() for c in d[4])} positive")
    if args.cv:
        learned, rule = [], []
        for held in data:
            train = [c for p, d in data.items() if p != held for c in d[4]]
            model = fit(matrix(train), np.array([c["y"] for c in train]))
            truth, _, _, racks, cands = data[held]
            prob = model.predict_proba(matrix(cands))[:, 1] if cands else np.array([])
            learned.append((held, *counts(truth, racks, pick(cands, prob, args.threshold))))
            rule_pots = [{"frame": p["frame"], "pos": p["pos"]} for r in racks for p in r["pots"] if not p["on_break"]]
            rule.append((held, *counts(truth, racks, rule_pots)))
            print(os.path.basename(held), "rule", rule[-1][1:], "learned", learned[-1][1:])
        report(rule, "rule (analyze.py)")
        report(learned, "learned, leave one clip out")
    if args.train:
        allc = [c for d in data.values() for c in d[4]]
        model = fit(matrix(allc), np.array([c["y"] for c in allc]))
        with open(args.train, "wb") as fh:
            pickle.dump(model, fh)
        print("saved", args.train)


if __name__ == "__main__":
    main()
