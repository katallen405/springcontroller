#!/usr/bin/env python3
"""Merge the video-coded times (video_coded_times.csv) into timelines/p*_timeline.csv.

Each coded time becomes a row whose event starts with "video: " (arm reset start,
arm motion start/end, researcher assist start/end, adjustment start/end, trial
start/end). The details column says which side and period it belongs to and how
far the arm was from the study start pose at that moment; the joint columns hold
the joint angles sampled from the bag. The side's video note goes in the notes
column of its first video row.

Safe to rerun: existing "video: " rows are removed first. build_bag_timeline.py
overwrites the timelines, so rerun this after it.

    source /opt/ros/kilted/setup.bash
    python3 add_video_events.py          # all participants
    python3 add_video_events.py 7 8
"""
import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import video_events as ve  # noqa: E402


def video_rows(pid, sides):
    rows = []
    for s in sides:
        cond = s["condition"]
        times = s["times"]
        state = ve.state_at(pid, cond, list(times.values()))
        period = {"": 1, "_2": 2, "_3": 3}
        first = True
        for col, event in ve.TIME_COLS:
            t = times.get(col)
            if t is None:
                continue
            detail = f"side {s['side']}"
            for suf, n in period.items():
                if col in (f"video_adj_start{suf}", f"video_adj_end{suf}"):
                    detail += f", period {n}"
            if col.startswith("video_adj") and s["row"].get("gripper_only", "").strip().lower() in ("y", "yes"):
                detail += ", gripper-only re-orientation"
            st = state.get(t)
            j = st["j"] if st else None
            dev, jn = ve.pose_dev(j)
            if dev is not None:
                cm = ve.ee_dist_cm(st["ee"], ve.start_ee(t))
                detail += (f"; from start pose: end effector {cm:.1f} cm, " if cm is not None else "; from start pose: ") + \
                          f"largest joint {dev:.1f} deg (j{jn})"
            path = ve.find_bag(pid, cond, t)
            if path is None:
                detail += "; outside this condition's bags (check the coded time)"
            row = {
                "participant": pid, "trial_type": cond, "event": event,
                "notes": s["row"].get("notes", "").strip() if first else "",
                "datetime": ve.fmt(t), "details": detail,
                "bag": os.path.basename(path) if path else "",
            }
            if j:
                for k, v in enumerate(j, 1):
                    row[f"j{k}_deg"] = f"{v:.2f}"
            rows.append(row)
            first = False
        for col, word in s["words"].items():
            if col == "arm_reset_start":
                text = {"before_bag": "arm reset to start pose before the bag started",
                        "not_reset": "arm NOT reset to the start pose"}[word]
                t0 = times.get("video_arm_motion_start") or times.get("video_adj_start")
                if t0:
                    rows.append({"participant": pid, "trial_type": cond,
                                 "event": "video: no arm reset in bag",
                                 "datetime": ve.fmt(t0), "details": f"side {s['side']}; {text}"})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("participants", nargs="*", type=int)
    args = ap.parse_args()
    sides = ve.load_video()
    pids = args.participants or sorted({s["participant"] for s in sides})
    for pid in pids:
        path = os.path.join(ve.TIMELINES, f"p{pid}_timeline.csv")
        with open(path, newline="") as f:
            reader = csv.DictReader(f)
            cols = reader.fieldnames
            rows = [r for r in reader if not r["event"].startswith("video: ")]
        new = video_rows(pid, [s for s in sides if s["participant"] == pid])
        rows += [{c: r.get(c, "") for c in cols} for r in new]
        rows.sort(key=lambda r: r["datetime"])
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
        print(f"p{pid}: +{len(new)} video events -> {path}")
    probs = [(s["participant"], s["condition"], s["side"], p) for s in sides for p in s["problems"]]
    for p in probs:
        print("coding problem: p%s %s s%s %s" % p)


if __name__ == "__main__":
    main()
