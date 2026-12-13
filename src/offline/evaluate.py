"""One accuracy number for the offline analysis: pot F1 over hand-counted clips (by default the held-out test set).

    python src/offline/evaluate.py                          # groundtruth/test/*.json
    python src/offline/evaluate.py --truth-dir groundtruth  # the tuning clips

Each truth file groundtruth/.../<clip>.json is scored against outputs/records/<clip>.jsonl, analyzed as run.py does
(the full rack's object balls: total_balls minus the cue ball). Pots in play are scored as score.py does.
    micro F1   all clips' pots pooled: found / truth and found / predicted over every pot
    macro F1   the mean of each clip's F1: every clip counts the same, however many pots it has
"""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from offline.analyze import analyze, predictions  # noqa: E402
from offline.score import load_record, score  # noqa: E402

RECORDS = os.path.join("outputs", "records")


def f1(found: int, truth: int, predicted: int) -> float:
    """F1 of pots: 1.0 when there was nothing to find and nothing was found."""
    if truth + predicted == 0:
        return 1.0
    return 2 * found / (truth + predicted)


def summary(clips: list) -> dict:
    """clips: [{"name", "truth", "predicted", "found", "exact", "racks", "breaks_right", "breaks"}] ->
    pooled numbers over them."""
    t, p, f = (sum(c[k] for c in clips) for k in ("truth", "predicted", "found"))
    racks = sum(c["racks"] for c in clips)
    breaks = sum(c["breaks"] for c in clips)
    return {"clips": len(clips), "pots": t, "recall": f / t if t else 1.0, "precision": f / p if p else 1.0,
            "micro_f1": f1(f, t, p), "macro_f1": sum(f1(c["found"], c["truth"], c["predicted"]) for c in clips)
            / len(clips) if clips else None, "exact_racks": sum(c["exact"] for c in clips) / racks if racks else None,
            "break_right": sum(c["breaks_right"] for c in clips) / breaks if breaks else None}


def clip_result(truth_path: str, record_path: str) -> dict:
    with open(truth_path, encoding="utf-8") as f:
        truth = json.load(f)
    header, frames = load_record(record_path)
    s = score(truth, predictions(analyze(frames, truth["total_balls"] - 1, header.get("fps"))))
    rows = s["racks"]
    broken = [x for x, r in zip(rows, truth["racks"]) if r["break"] is not None]
    return {"name": os.path.splitext(os.path.basename(truth_path))[0], "truth": sum(x["truth"] for x in rows),
            "predicted": sum(x["predicted"] for x in rows), "found": sum(x["found"] for x in rows),
            "exact": sum(x["exact"] for x in rows), "racks": len(rows),
            "breaks_right": sum(x["break_predicted"] == x["break_truth"] for x in broken), "breaks": len(broken)}


def main() -> None:
    a = argparse.ArgumentParser(description="Pot F1 of the offline analysis over hand-counted clips")
    a.add_argument("--truth-dir", default=os.path.join("groundtruth", "test"))
    a.add_argument("--records", default=RECORDS, help="folder of the recordings (default outputs/records)")
    args = a.parse_args()
    clips, missing = [], []
    for path in sorted(glob.glob(os.path.join(args.truth_dir, "*.json"))):
        record = os.path.join(args.records, os.path.splitext(os.path.basename(path))[0] + ".jsonl")
        if os.path.exists(record):
            clips.append(clip_result(path, record))
        else:
            missing.append(os.path.basename(path))
    print(f"{'clip':<34} {'pots':>4} {'pred':>4} {'found':>5} {'recall':>6} {'prec':>5} {'F1':>5} {'exact racks':>11}")
    for c in clips:
        print(f"{c['name']:<34} {c['truth']:>4} {c['predicted']:>4} {c['found']:>5} "
              f"{c['found'] / c['truth'] if c['truth'] else 1:>6.0%} {c['found'] / c['predicted'] if c['predicted'] else 1:>5.0%} "
              f"{f1(c['found'], c['truth'], c['predicted']):>5.2f} {c['exact']:>5}/{c['racks']:<5}")
    if not clips:
        sys.exit(f"no clip in {args.truth_dir} has a recording in {args.records}")
    s = summary(clips)
    print(f"\n{s['clips']} clips, {s['pots']} pots in play: recall {s['recall']:.0%}, precision {s['precision']:.0%}")
    print(f"pot F1: micro {s['micro_f1']:.2f} (pots pooled), macro {s['macro_f1']:.2f} (mean over clips)")
    print(f"exact racks {s['exact_racks']:.0%}, balls potted on the break right {s['break_right']:.0%} of breaks")
    if missing:
        print("no recording: " + ", ".join(missing))


if __name__ == "__main__":
    main()
