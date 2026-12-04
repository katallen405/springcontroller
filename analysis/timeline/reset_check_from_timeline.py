#!/usr/bin/env python3
"""Check each side-1 adjustment run for a proper reset to the study start pose,
using the per-participant timelines (build_bag_timeline.py) and the logged
adjustment start times (corrected/adjustment_times.csv).

For every side-1 run it reports:
  - last "arm moved to start position" event before the logged start (if in the bag)
  - how far the arm was from the start pose (max abs joint difference, deg, against
    the Sep 6 preset or the Sep 5 preset, whichever is closer) at bag start and at
    the first torque-on before the logged start (Pose/Position)
  - any button moves between the reset and the logged start (KT demo/practice)
  - first hands-on motion after the last pre-start torque-on, and its lead over the
    logged start (late logged start)
  - an automatic outcome: reset_in_bag / reset_before_bag / not_reset / timing_error

Usage:
    python3 reset_check_from_timeline.py            # -> reset_check_from_timeline.csv
    python3 reset_check_from_timeline.py --print
"""
import argparse
import csv
import glob
import math
import os
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
# Study data folder (de-identified): set CQHRI_DATA to override.
DATA = os.path.expanduser(os.environ.get(
    "CQHRI_DATA", "~/Dropbox/Research/CQHRI/deidentified_study_data"))
OUTDIR = os.path.join(DATA, "timeline_tools")  # where the CSV reports are written
ADJ = os.path.join(DATA, "corrected", "adjustment_times.csv")
TL = os.path.join(DATA, "timelines")
OUT = os.path.join(OUTDIR, "reset_check_from_timeline.csv")

NEW_POSE = [math.degrees(x) for x in [1.0059, 1.2001, -1.2323, 1.3244, -2.7061, -1.9298, 0.9780]]
OLD_POSE = [63.9365, 68.7546, -70.6080, 75.8835, -155.0502, -110.5705, 56.0363]  # Sep 5 (p1-p4)
AT_POSE_DEG = 2.0


def ts(s):
    return datetime.fromisoformat(s.replace(" ", "T"))


def joints(r):
    try:
        return [float(r[f"j{i}_deg"]) for i in range(1, 8)]
    except (KeyError, ValueError):
        return None


def dev(j):
    if j is None:
        return float("nan")
    d = lambda pose: max(abs((a - b + 180) % 360 - 180) for a, b in zip(j, pose))
    return min(d(NEW_POSE), d(OLD_POSE))


def load_timelines():
    out = {}
    for f in glob.glob(os.path.join(TL, "p*_timeline.csv")):
        pid = int(os.path.basename(f)[1:].split("_")[0])
        rows = [r for r in csv.DictReader(open(f)) if r["datetime"]]
        for r in rows:
            r["t"] = ts(r["datetime"])
        out[pid] = sorted(rows, key=lambda r: r["t"])
    return out


def hms(t):
    return t.strftime("%H:%M:%S") if t else ""


def check(a, tl):
    pid = int(a["Participant"][1:])
    cond = a["Condition"]
    start = ts(a["Adjustment Start"])
    ev = [r for r in tl[pid] if r["trial_type"] == cond]
    with_j = [r for r in ev if joints(r)]
    first = with_j[0] if with_j else None
    pre = [r for r in ev if r["t"] <= start]

    resets = [r for r in pre if r["event"] == "arm moved to start position"
              and "SUCCEEDED" in (r["details"] or "SUCCEEDED")]
    last_reset = resets[-1]["t"] if resets else None
    reset_after = [r for r in ev if r["event"] == "arm moved to start position" and r["t"] > start]

    ons = [r for r in pre if r["event"] == "torque mode activated"]
    # torque-on that the run actually started from: last one after the last reset,
    # else the last one before the start
    ons_after_reset = [r for r in ons if last_reset is None or r["t"] >= last_reset]
    on = ons_after_reset[0] if ons_after_reset else (ons[-1] if ons else None)

    since = last_reset or (first["t"] if first else start)
    buttons = [r for r in pre if r["event"] == "arm moved with buttons" and r["t"] > since]

    hands_from = on["t"] if on else since
    hands = [r for r in ev if r["event"] == "hands-on motion start" and r["t"] >= hands_from]
    first_hands = hands[0]["t"] if hands else None

    bag_dev = dev(joints(first)) if first else float("nan")
    on_dev = dev(joints(on)) if on else float("nan")

    if cond == "KT":
        if last_reset:
            outcome = "reset_in_bag"
        elif reset_after:
            outcome = "timing_error"  # reset only after the logged start
        elif bag_dev <= AT_POSE_DEG:
            outcome = "reset_before_bag"
        else:
            outcome = "not_reset"
    else:
        if on_dev <= AT_POSE_DEG:
            outcome = "reset_in_bag" if last_reset else "reset_before_bag"
        else:
            outcome = "not_reset"

    return {
        "participant": pid,
        "condition": cond,
        "logged_start": hms(start),
        "last_reset": hms(last_reset),
        "reset_lead_s": round((start - last_reset).total_seconds()) if last_reset else "",
        "reset_after_start": hms(reset_after[0]["t"]) if reset_after else "",
        "bag_start_dev_deg": round(bag_dev, 1),
        "torque_on": hms(on["t"]) if on else "",
        "torque_on_dev_deg": "" if on is None else round(on_dev, 1),
        "n_torque_on_before_start": len(ons),
        "button_moves_after_reset": len(buttons),
        "first_hands_on": hms(first_hands),
        "hands_on_lead_s": round((start - first_hands).total_seconds()) if first_hands and first_hands < start else "",
        "outcome": outcome,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--print", action="store_true")
    args = ap.parse_args()
    tl = load_timelines()
    adj = [a for a in csv.DictReader(open(ADJ)) if a["Side"] == "1"]
    order = {"KT": 0, "Pose": 1, "Position": 2}
    rows = sorted((check(a, tl) for a in adj), key=lambda r: (order[r["condition"]], r["participant"]))
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    if args.print:
        for r in rows:
            print(" ".join(f"{k}={v}" for k, v in r.items()))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
