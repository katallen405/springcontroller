#!/usr/bin/env python3
"""Compare the video-coded times (video_coded_times.csv) with the logged times
and with the rosbag timelines, side by side, for every side that has been coded.

Differences are signed, in seconds, always "other minus video", so a positive
number means the other source is LATER than the video.

  logged vs video   logged_adj_start/end, logged_trial_start/end - video values
                    (how wrong the hand-entered log is). For sides with several coded
                    adjustment periods, the logged start/end is compared with the NEAREST
                    coded period start/end.
  timeline vs video
    adj_start   first hands-on or button motion starting in [video_adj_start-10 s,
                video_adj_end] - video_adj_start.  Biased late: the detector only
                sees hands that MOVE the arm, not hands resting on it.
    adj_end     last hands-on or button motion ending in [video_adj_start,
                video_trial_start+10 s] - video_adj_end.  Biased early for the same reason.
    reset       nearest "arm moved to start position" event within +-45 s of
                arm_reset_start - arm_reset_start (video value is rough by design).
    torque_on   nearest "torque mode activated" within +-30 s of
                video_arm_motion_start - video_arm_motion_start (Position/Pose).
    motion_end  nearest "spring-driven motion end" within +-30 s of
                video_arm_motion_end - video_arm_motion_end (Position/Pose).

Bare HH:MM:SS video values get their date from the row's logged_adj_start; '-'
and blanks mean "not coded". Writes $CQHRI_DATA/timeline_tools/video_vs_timeline.csv.

Usage: python3 compare_video_to_timeline.py [--participants 1-15] [--exclude 14]
"""
import argparse
import csv
import os
import statistics as st
from datetime import datetime, timedelta

from timing_check import load_timeline, motion_intervals, norm

HERE = os.path.dirname(os.path.abspath(__file__))
# Study data folder (de-identified): set CQHRI_DATA to override.
DATA = os.path.expanduser(os.environ.get(
    "CQHRI_DATA", "~/Dropbox/Research/CQHRI/deidentified_study_data"))
OUTDIR = os.path.join(DATA, "timeline_tools")  # where the CSV reports are written
FORMATS = ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%H:%M:%S", "%H:%M")


def parse(s, day):
    s = (s or "").strip()
    if s in ("", "-", "n/a", "NA"):
        return None
    for fmt in FORMATS:
        try:
            t = datetime.strptime(s, fmt)
        except ValueError:
            continue
        return t if t.year > 1900 else datetime.combine(day, t.time())
    return None


def sec(a, b):
    return None if a is None or b is None else (a - b).total_seconds()


def nearest(times, ref, window):
    c = [t for t in times if abs((t - ref).total_seconds()) <= window]
    return min(c, key=lambda t: abs((t - ref).total_seconds())) if c else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--participants", default="1-15")
    ap.add_argument("--exclude", default="14", help="comma-separated participant numbers to skip")
    ap.add_argument("--csv", default=os.path.join(DATA, "video_coded_times.csv"))
    a = ap.parse_args()
    lo, hi = (int(x) for x in a.participants.split("-"))
    skip = {int(x) for x in a.exclude.split(",") if x}

    tls = {}
    out = []
    skipped = []
    for r in csv.DictReader(open(a.csv, newline="", encoding="utf-8-sig")):
        p, cond, side = int(r["participant"]), r["condition"], int(r["side"])
        if not (lo <= p <= hi) or p in skip:
            continue
        day = datetime.fromisoformat(r["logged_adj_start"].replace(" ", "T")).date()
        V = {k: parse(r.get(k), day) for k in
             ("video_adj_start", "video_adj_end", "video_adj_start_2", "video_adj_end_2", "video_adj_start_3", "video_adj_end_3",
              "video_trial_start", "video_trial_end", "arm_reset_start", "video_arm_motion_start",
              "video_arm_motion_end")}
        if not (V["video_adj_start"] and V["video_adj_end"]):
            continue
        L0 = parse(r.get("logged_adj_start"), day)
        typo = [k for k, v in V.items() if v and abs((v - L0).total_seconds()) > 3600]
        if typo:  # e.g. "1:33:04" typed for 17:33:04; leave this row out of the statistics
            skipped.append(f"p{p} {cond} s{side}: {', '.join(typo)} is >1 h from the log (typo?): "
                           + ", ".join(f"{k}={r.get(k)!r}" for k in typo))
            continue
        v_end = V["video_adj_end_3"] or V["video_adj_end_2"] or V["video_adj_end"]
        L = {k: parse(r.get(k), day) for k in
             ("logged_adj_start", "logged_adj_end", "logged_trial_start", "logged_trial_end")}
        if p not in tls:
            tls[p] = load_timeline(p)
        tl = tls[p]
        c = norm(cond)
        hands = motion_intervals(tl, c, kinds=("hands-on motion",))
        pairs = [(V["video_adj_start"], V["video_adj_end"]), (V["video_adj_start_2"], V["video_adj_end_2"]),
                 (V["video_adj_start_3"], V["video_adj_end_3"])]
        pairs = [(b, e) for b, e in pairs if b and e]

        def nearest_diff(logged, bounds):  # signed logged - nearest coded boundary (any period)
            return min((sec(logged, b) for b in bounds), key=abs) if logged and bounds else None

        d = dict(participant=p, condition=cond, side=side,
                 gripper_only=r.get("gripper_only", ""),
                 log_adj_start=nearest_diff(L["logged_adj_start"], [b for b, _ in pairs]),
                 log_adj_end=nearest_diff(L["logged_adj_end"], [e for _, e in pairs]),
                 log_trial_start=sec(L["logged_trial_start"], V["video_trial_start"]),
                 log_trial_end=sec(L["logged_trial_end"], V["video_trial_end"]))
        # timeline hands-on / button motion
        starts = [s for s, e in hands if V["video_adj_start"] - timedelta(seconds=10) <= s <= v_end]
        d["tl_adj_start"] = sec(min(starts), V["video_adj_start"]) if starts else None
        ref = V["video_trial_start"] or v_end
        ends = [e for s, e in hands if V["video_adj_start"] <= e <= ref + timedelta(seconds=10)]
        d["tl_adj_end"] = sec(max(ends), v_end) if ends else None
        # arm reset
        resets = [x["t"] for x in tl if norm(x["trial_type"]) == c and x["event"] == "arm moved to start position"]
        d["tl_reset"] = sec(nearest(resets, V["arm_reset_start"], 45), V["arm_reset_start"]) if V["arm_reset_start"] else None
        # torque on / spring motion end (Position, Pose)
        if c != "kt" and V["video_arm_motion_start"]:
            tq = [x["t"] for x in tl if norm(x["trial_type"]) == c and x["event"] == "torque mode activated"]
            d["tl_torque_on"] = sec(nearest(tq, V["video_arm_motion_start"], 30), V["video_arm_motion_start"])
        if c != "kt" and V["video_arm_motion_end"]:
            me = [x["t"] for x in tl if norm(x["trial_type"]) == c and x["event"] == "spring-driven motion end"]
            d["tl_motion_end"] = sec(nearest(me, V["video_arm_motion_end"], 30), V["video_arm_motion_end"])
        # several periods are summed (gaps between them are not adjustment time)
        d["video_adj_s"] = sum(sec(e, b) for b, e in pairs if b and e)
        d["logged_adj_s"] = sec(L["logged_adj_end"], L["logged_adj_start"])
        out.append(d)

    cols = ["participant", "condition", "side", "gripper_only", "video_adj_s", "logged_adj_s", "log_adj_start",
            "log_adj_end", "log_trial_start", "log_trial_end", "tl_adj_start", "tl_adj_end", "tl_reset",
            "tl_torque_on", "tl_motion_end"]
    path = os.path.join(OUTDIR, "video_vs_timeline.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for d in out:
            w.writerow({k: (round(v, 1) if isinstance(v, float) else v) for k, v in d.items()})
    print(f"{len(out)} coded sides (participants {lo}-{hi}, skipping {sorted(skip)}) -> {path}\n")
    print(f"{'measure (other - video, s)':<30}{'n':>4}{'median':>8}{'IQR':>14}{'<=5s':>7}{'<=20s':>7}{'max|d|':>8}")
    for k in cols[6:]:
        v = [d[k] for d in out if d.get(k) is not None]
        if not v:
            continue
        q = st.quantiles(v, n=4) if len(v) > 3 else (min(v), st.median(v), max(v))
        print(f"{k:<30}{len(v):>4}{st.median(v):>8.1f}{f'{q[0]:.1f}..{q[2]:.1f}':>14}"
              f"{sum(abs(x) <= 5 for x in v) / len(v):>7.0%}{sum(abs(x) <= 20 for x in v) / len(v):>7.0%}"
              f"{max(abs(x) for x in v):>8.0f}")
    dv = [(d["video_adj_s"], d["logged_adj_s"]) for d in out if d["logged_adj_s"] is not None]
    err = [l - v for v, l in dv]
    print(f"\nadjustment duration, logged - video: median {st.median(err):+.1f} s, "
          f"mean {st.mean(err):+.1f} s, mean |d| {st.mean(abs(x) for x in err):.1f} s, max |d| {max(abs(x) for x in err):.0f} s")
    print("\nrows left out of the statistics:")
    for x in skipped:
        print("  ", x)
    print("\nlargest disagreements (|d| > 20 s):")
    for d in out:
        bad = [f"{k}={d[k]:+.0f}" for k in cols[6:] if isinstance(d.get(k), float) and abs(d[k]) > 20]
        if bad:
            print(f"  p{d['participant']} {d['condition']} s{d['side']}: " + ", ".join(bad))


if __name__ == "__main__":
    main()
