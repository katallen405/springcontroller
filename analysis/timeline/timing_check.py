#!/usr/bin/env python3
"""Cross-check the logged adjustment/trial times against the per-participant
timelines (build_bag_timeline.py) to find possible timing errors.

Inputs (relative to deidentified_study_data/):
  corrected/adjustment_times.csv         adjustment start/end per participant, condition, side
  corrected/event_log_N_corrected.csv    Adjustment start/end, Trial start/end events
  timelines/pN_timeline.csv              bag start/end, arm motion, resets

For every (participant, condition, side) it reports flags:
  log_dup_or_missing   event log has != 1 of Adjustment start/end or Trial start/end
  order                adjustment start < end < trial start < trial end is violated
  adj_vs_log           adjustment_times differs from every event-log start/end by > TOL s
  not_in_bag           adjustment start or trial end falls outside that condition's rosbag
  motion_before_start  hand/button motion > MOTION_S s in the 30 s before the logged start (late start)
  motion_after_end     arm moved > MOTION_S s in the 30 s after the logged end (early end)
  no_motion_in_adj     < 1 s of arm motion inside the adjustment window
  reset_in_window      "arm moved to start position" inside the adjustment window
  short / long         adjustment shorter than SHORT_S or longer than LONG_S

Usage:  python3 timing_check.py [--print]      # -> $CQHRI_DATA/timeline_tools/timing_check.csv
"""
import csv
import glob
import os
import re
import sys
from datetime import datetime, timedelta

HERE = os.path.dirname(os.path.abspath(__file__))
# Study data folder (de-identified): set CQHRI_DATA to override.
DATA = os.path.expanduser(os.environ.get(
    "CQHRI_DATA", "~/Dropbox/Research/CQHRI/deidentified_study_data"))
OUTDIR = os.path.join(DATA, "timeline_tools")  # where the CSV reports are written
TOL, MOTION_S, SHORT_S, LONG_S = 3.0, 3.0, 5, 240


def ts(s):
    return datetime.fromisoformat(s.strip().replace(" ", "T"))


def norm(c):
    return c.strip().lower()


def overlap(intervals, a, b):
    return sum(max(0.0, (min(e, b) - max(s, a)).total_seconds()) for s, e in intervals)


def load_timeline(p):
    rows = list(csv.DictReader(open(os.path.join(DATA, "timelines", f"p{p}_timeline.csv"))))
    for r in rows:
        r["t"] = ts(r["datetime"])
    rows.sort(key=lambda r: r["t"])
    return rows


def motion_intervals(rows, cond, kinds=("hands-on motion", "spring-driven motion", "spring repositioning motion"), buttons=True):
    iv, open_t = [], {}
    for r in rows:
        if norm(r["trial_type"]) != cond:
            continue
        e = r["event"]
        for kind in kinds:
            if e == kind + " start":
                open_t[kind] = r["t"]
            elif e == kind + " end" and kind in open_t:
                iv.append((open_t.pop(kind), r["t"]))
        if buttons and e == "arm moved with buttons":
            m = re.search(r"until (\d\d:\d\d:\d\d(?:\.\d+)?)", r["details"])
            if m:
                end = datetime.combine(r["t"].date(), datetime.strptime(m.group(1)[:8], "%H:%M:%S").time())
                iv.append((r["t"], max(end, r["t"])))
    return iv


def main():
    adj = {}
    for r in csv.DictReader(open(os.path.join(DATA, "corrected", "adjustment_times.csv"))):
        try:
            adj[(int(r["Participant"].lstrip("p")), norm(r["Condition"]), int(r["Side"]))] = (
                ts(r["Adjustment Start"]), ts(r["Adjustment End"]), r["Total Adjustment Time"])
        except (ValueError, KeyError):
            print("skipping unparsable adjustment row:", r)
    out = []
    for p in sorted({k[0] for k in adj}):
        # event log, grouped by (condition, side)
        log = {}
        for r in csv.DictReader(open(os.path.join(DATA, "corrected", f"event_log_{p}_corrected.csv"))):
            m = re.match(r"(.*) side (\d)", r["condition"] or "")
            if m and r["event"] in ("Adjustment start", "Adjustment end", "Trial start", "Trial end"):
                log.setdefault((norm(m.group(1)), int(m.group(2))), {}).setdefault(r["event"], []).append(ts(r["timestamp"]))
        tl = load_timeline(p)
        for (pp, cond, side), (a0, a1, tot) in sorted(adj.items()):
            if pp != p:
                continue
            L = log.get((cond, side), {})
            flags, info = [], {}
            n = {k: len(L.get(k, [])) for k in ("Adjustment start", "Adjustment end", "Trial start", "Trial end")}
            if any(v != 1 for v in n.values()):
                flags.append("log_dup_or_missing(" + ",".join(f"{k.split()[0][0]}{k.split()[1][0]}={v}" for k, v in n.items() if v != 1) + ")")
            ts0 = (L.get("Trial start") or [None])[-1]
            te = (L.get("Trial end") or [None])[-1]
            if not (a0 < a1 and (ts0 is None or a1 <= ts0) and (te is None or ts0 is None or ts0 < te)):
                flags.append("order")
            for nm, val, key in (("start", a0, "Adjustment start"), ("end", a1, "Adjustment end")):
                cands = L.get(key, [])
                if cands and min(abs((val - c).total_seconds()) for c in cands) > TOL:
                    d = min(((val - c).total_seconds() for c in cands), key=abs)
                    flags.append(f"adj_vs_log({nm} {d:+.0f}s)")
            if abs((a1 - a0).total_seconds() - float(tot or 0)) > 1.5:
                flags.append("total_mismatch")
            dur = (a1 - a0).total_seconds()
            if dur < SHORT_S:
                flags.append("short")
            if dur > LONG_S:
                flags.append("long")
            bags = [(r["t"], next((x["t"] for x in tl if x["event"] == "rosbag ended" and x["bag"] == r["bag"]), None))
                    for r in tl if r["event"] == "rosbag started" and norm(r["trial_type"]) == cond]
            end_ref = te or a1
            if not any(b0 <= a0 and (b1 is None or end_ref <= b1) for b0, b1 in bags):
                flags.append("not_in_bag")
            iv = motion_intervals(tl, cond, kinds=("hands-on motion",))  # human-driven only; spring settling is not a timing signal
            pre = overlap(iv, a0 - timedelta(seconds=30), a0)
            post = overlap(iv, a1, a1 + timedelta(seconds=30)) if ts0 is None else overlap(iv, a1, min(a1 + timedelta(seconds=30), ts0))
            inw = overlap(iv, a0, a1)
            if pre > MOTION_S:
                flags.append(f"motion_before_start({pre:.0f}s)")
            if post > MOTION_S:
                flags.append(f"motion_after_end({post:.0f}s)")
            if inw < 1:
                flags.append("no_motion_in_adj")
            if any(r["event"] == "arm moved to start position" and norm(r["trial_type"]) == cond and a0 <= r["t"] <= a1 for r in tl):
                flags.append("reset_in_window")
            out.append(dict(participant=p, condition=cond, side=side, adj_start=a0.isoformat(), adj_end=a1.isoformat(),
                            adj_s=int(dur), motion_before30=round(pre, 1), motion_in_adj=round(inw, 1),
                            motion_after30=round(post, 1), flags="; ".join(flags)))
    path = os.path.join(OUTDIR, "timing_check.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    bad = [r for r in out if r["flags"]]
    print(f"{len(out)} sides checked, {len(bad)} with flags -> {path}")
    if "--print" in sys.argv:
        for r in bad:
            print(f"p{r['participant']} {r['condition']} s{r['side']} {r['adj_start'][11:]}: {r['flags']}")


if __name__ == "__main__":
    main()
