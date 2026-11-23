"""Score predicted racks and pots against a hand-counted ground truth (groundtruth/<video>.json).

    python src/offline/score.py --truth groundtruth/pool.json --record outputs/records/pool.jsonl

Predictions: {"rack_starts": [frame, ...], "pots": [frame, ...]} (1-based video frames).
  * A rack start is found when it falls in [break_lo - rack_lead, break_hi + tol] (racking comes before the break).
  * Pots are scored per rack, inside [break_lo (or 0), end + tol]: a pot is found when a predicted pot frame falls in
    [seen - tol, gone + tol]; each predicted pot is used once. A rack is exact when its pot count is right.
"""
import argparse
import json


def load_record(path: str):
    """(header, frames) from a recording made by record.py."""
    with open(path, encoding="utf-8") as f:
        header = json.loads(f.readline())
        frames = [json.loads(line) for line in f if line.strip()]
    return header, frames


def online_predictions(frames: list) -> dict:
    """Racks and pots of the live pipeline: [NEW RACK] events, and each rise of the potted count is a pot
    (a fall takes back the latest pots: a false pot or a recount down)."""
    starts, pots, prev = [], [], 0
    for fr in frames:
        if any(e.startswith("[NEW RACK]") for e in fr["events"]):
            starts.append(fr["f"])
            prev = 0
        n = fr["potted"]
        if n > prev:
            pots += [fr["f"]] * (n - prev)
        elif n < prev:
            del pots[len(pots) - (prev - n):]
        prev = n
    return {"rack_starts": starts, "pots": pots, "potted": [(fr["f"], fr["potted"]) for fr in frames]}


def potted_at(series: list, frame: int) -> int | None:
    """Potted count shown at the last recorded frame <= frame."""
    shown = None
    for f, n in series:
        if f > frame:
            break
        shown = n
    return shown


def score(truth: dict, pred: dict, tol: int = 30, rack_lead: int = 600) -> dict:
    racks = truth["racks"]
    starts = sorted(pred["rack_starts"])
    used_starts: set = set()
    found_racks = 0
    for r in racks:
        if r["break"] is None:
            continue
        lo, hi = r["break"][0] - rack_lead, r["break"][1] + tol
        hit = next((i for i, s in enumerate(starts) if i not in used_starts and lo <= s <= hi), None)
        if hit is not None:
            used_starts.add(hit)
            found_racks += 1

    pots = sorted(pred["pots"])
    split = "break_pots" in pred  # pots on the break scored apart (the break's result), else with the others
    total = truth.get("total_balls", 11)
    rows = []
    for k, r in enumerate(racks):
        lo = r["break"][0] if r["break"] else 0
        hi = r["end"] + tol
        mine = [p for p in pots if lo <= p <= hi]
        play = [t for t in r["pots"] if not (split and t.get("on_break"))]
        on_break = len(r["pots"]) - len(play)
        free = list(mine)
        found = 0
        for t in sorted(play, key=lambda t: t["gone"]):
            hit = next((p for p in free if t["seen"] - tol <= p <= t["gone"] + tol), None)
            if hit is not None:
                free.remove(hit)
                found += 1
        row = {"rack": k + 1, "truth": len(play), "predicted": len(mine), "found": found,
               "missed": len(play) - found, "false": len(free), "exact": len(mine) == len(play)}
        if split:
            row["break_truth"] = on_break
            row["break_predicted"] = sum(1 for p in pred["break_pots"] if lo <= p <= hi)
            row["exact"] = row["exact"] and row["break_predicted"] == on_break
        if "potted" in pred:  # the count on screen just before re-racking vs balls off the table
            row["final_truth"] = total - len(r["left"])
            row["final"] = potted_at(pred["potted"], r["end"] - 1)
        rows.append(row)

    n_truth = sum(x["truth"] for x in rows)
    n_pred = sum(x["predicted"] for x in rows)
    n_found = sum(x["found"] for x in rows)
    with_break = sum(1 for r in racks if r["break"] is not None)
    finals = [x for x in rows if "final" in x]
    broken = [x for x, r in zip(rows, racks) if "break_truth" in x and r["break"] is not None]
    return {
        "break_right": sum(x["break_predicted"] == x["break_truth"] for x in broken) / len(broken) if broken else None,
        "final_right": sum(x["final"] == x["final_truth"] for x in finals) / len(finals) if finals else None,
        "racks": rows,
        "rack_split": {"truth": with_break, "found": found_racks, "extra": len(starts) - len(used_starts)},
        "exact_racks": sum(x["exact"] for x in rows) / len(rows) if rows else 1.0,
        "pot_recall": n_found / n_truth if n_truth else 1.0,
        "pot_precision": n_found / n_pred if n_pred else 1.0,
    }


def format_report(s: dict) -> str:
    lines = ["rack  pots: truth  predicted  found  missed  false  on break: truth  predicted  exact"
             "   potted at end: truth  shown"]
    for x in s["racks"]:
        end = f"   {x['final_truth']:>19}  {x['final']!s:>5}" if "final" in x else ""
        brk = f"{x['break_truth']:>15}  {x['break_predicted']:>9}" if "break_truth" in x else " " * 26
        lines.append(f"{x['rack']:>4}  {x['truth']:>11}  {x['predicted']:>9}  {x['found']:>5}  {x['missed']:>6}  "
                     f"{x['false']:>5}  {brk}  {'yes' if x['exact'] else 'no':>5}{end}")
    rs = s["rack_split"]
    lines += [
        f"rack split: {rs['found']}/{rs['truth']} racks found, {rs['extra']} extra",
        f"exact racks: {s['exact_racks']:.0%}   pot recall: {s['pot_recall']:.0%}   pot precision: {s['pot_precision']:.0%}",
    ]
    if s.get("break_right") is not None:
        lines.append(f"balls potted on the break right: {s['break_right']:.0%} of breaks")
    if s["final_right"] is not None:
        lines.append(f"potted count right at rack end: {s['final_right']:.0%}")
    return "\n".join(lines)


def main() -> None:
    a = argparse.ArgumentParser(description="Score a recording against ground truth")
    a.add_argument("--truth", required=True)
    a.add_argument("--record", required=True)
    args = a.parse_args()
    with open(args.truth, encoding="utf-8") as f:
        truth = json.load(f)
    _header, frames = load_record(args.record)
    print(format_report(score(truth, online_predictions(frames))))


if __name__ == "__main__":
    main()
