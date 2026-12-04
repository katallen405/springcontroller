#!/usr/bin/env python3
"""Summaries of procedure deviations, from video_coded_times.csv plus the bag
timelines (timelines/p*_timeline.csv) and the joint states in the bags.

Writes to $CQHRI_DATA/timeline_tools/:
  not_reset.csv              side-1 runs where the arm was not reset to the start pose
  researcher_adjustments.csv researcher touches / demos after the start pose was set,
                             with how far the arm was from the start pose
  procedure_anomalies.csv    faults, spring auto-disables, torque freezes, aborted
                             resets, unlogged and extra gripper actions, and the
                             video notes, each with participant, condition, side, phase
  coding_issues.csv          coded times that look wrong (unparsable, out of order,
                             outside the bag)

    source /opt/ros/kilted/setup.bash
    python3 procedure_summary.py
"""
import csv
import os
import re
import sys
from datetime import datetime, timedelta

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import video_events as ve  # noqa: E402

OUT = ve.OUTDIR
GROUP_S = 15  # anomaly events of one kind closer than this are one episode


def load_timeline(pid):
    rows = []
    for r in csv.DictReader(open(os.path.join(ve.TIMELINES, f"p{pid}_timeline.csv"))):
        if r["datetime"] and not r["event"].startswith("video: "):
            r["t"] = datetime.fromisoformat(r["datetime"])
            rows.append(r)
    return sorted(rows, key=lambda r: r["t"])


def side_phases(s1, s2):
    """[(t0, t1, side, phase)] covering one condition, from the video-coded times."""
    def span(s):
        per = ve.adjustment_periods(s)
        a0 = per[0][0] if per else None
        a1 = max((b or a for a, b in per), default=None)
        return a0, a1, s["times"].get("video_trial_start"), s["times"].get("video_trial_end")

    lo, hi = datetime.min, datetime.max
    a0, a1, d0, d1 = span(s1)
    b0, b1, e0, e1 = span(s2)
    m2 = s2["times"].get("video_arm_motion_start")
    if m2 and b0 and m2 > b0:
        m2 = None
    if m2 and d1 and m2 < d1:
        m2 = None
    marks = [(lo, 1, "before side-1 adjustment (reset/setup)"),
             (a0, 1, "side-1 adjustment"), (d0 or a1, 1, "side-1 drawing"),
             (d1, "", "between sides"),
             (m2, 2, "side-2 arm setup (torque on, before adjustment)"),
             (b0, 2, "side-2 adjustment"), (e0 or b1, 2, "side-2 drawing"),
             (e1, "", "after side 2")]
    marks = [m for m in marks if m[0] is not None]
    out = []
    for i, (t, side, phase) in enumerate(marks):
        out.append((t, marks[i + 1][0] if i + 1 < len(marks) else hi, side, phase))
    return out


def locate(phases, t):
    for a, b, side, phase in phases:
        if a <= t < b:
            return side, phase
    return "", ""


def coding_issues(sides):
    issues = []
    for s in sides:
        key = (s["participant"], s["condition"], s["side"])
        for p in s["problems"]:
            issues.append((*key, p))
        T = s["times"]
        pairs = [("video_arm_motion_start", "video_arm_motion_end"),
                 ("researcher_assist_start", "researcher_assist_end"),
                 ("video_adj_start", "video_adj_end"), ("video_adj_start_2", "video_adj_end_2"),
                 ("video_adj_start_3", "video_adj_end_3"),
                 ("video_trial_start", "video_trial_end")]
        for a, b in pairs:
            if a in T and b in T and T[b] < T[a]:
                issues.append((*key, f"{b} ({ve.hms(T[b])}) is before {a} ({ve.hms(T[a])})"))
            if a in T and b not in T and not s["row"].get(b, "").strip():
                issues.append((*key, f"{a} has no {b}"))
        for col, t in T.items():
            if ve.find_bag(s["participant"], s["condition"], t) is None:
                issues.append((*key, f"{col} {ve.hms(t)} is outside this condition's bags"))
    # side 2 should start after side 1 ends
    by = {(s["participant"], s["condition"], s["side"]): s for s in sides}
    for (p, c, sd), s in by.items():
        if sd != 2 or (p, c, 1) not in by:
            continue
        end1 = by[(p, c, 1)]["times"].get("video_trial_end")
        for col, t in s["times"].items():
            if end1 and t < end1 - timedelta(seconds=1):
                issues.append((p, c, 2, f"{col} {ve.hms(t)} is before side-1 trial end {ve.hms(end1)}"))
    return issues


def main():
    sides = ve.load_video()
    by = {(s["participant"], s["condition"], s["side"]): s for s in sides}
    pids = sorted({s["participant"] for s in sides})
    tl = {p: load_timeline(p) for p in pids}

    # ---------------------------------------------------------- (1) not reset
    nr = []
    for s in sides:
        if s["side"] != 1 or s["words"].get("arm_reset_start") != "not_reset":
            continue
        p, c = s["participant"], s["condition"]
        T = s["times"]
        t_on = T.get("video_arm_motion_start")
        t_adj = T.get("video_adj_start")
        stt = ve.state_at(p, c, [t for t in (t_on, t_adj) if t])
        j = {t: (v["j"] if v else None) for t, v in stt.items()}
        d_on = ve.pose_dev(j.get(t_on)) if t_on else (None, None)
        d_adj = ve.pose_dev(j.get(t_adj)) if t_adj else (None, None)
        cm = lambda t: ve.ee_dist_cm(stt[t]["ee"], ve.start_ee(t)) if t and stt.get(t) else None
        per = ve.adjustment_periods(s)
        total = sum(((b or a) - a).total_seconds() for a, b in per)
        nr.append(dict(participant=p, condition=c, side=1,
                       torque_on=ve.hms(t_on),
                       ee_from_start_at_torque_on_cm=f"{cm(t_on):.1f}" if cm(t_on) is not None else "",
                       ee_from_start_at_participant_start_cm=f"{cm(t_adj):.1f}" if cm(t_adj) is not None else "",
                       dev_at_torque_on_deg=f"{d_on[0]:.1f}" if d_on[0] is not None else "",
                       participant_start=ve.hms(t_adj),
                       dev_at_participant_start_deg=f"{d_adj[0]:.1f}" if d_adj[0] is not None else "",
                       largest_joint=f"j{d_adj[1]}" if d_adj[1] else "",
                       video_adjustment_s=round(total),
                       notes=s["row"].get("notes", "").strip()))
    write("not_reset.csv", nr)

    # --------------------------------------- (2) researcher adjustments
    ra = []
    for s in sides:
        T = s["times"]
        a, b = T.get("researcher_assist_start"), T.get("researcher_assist_end")
        if not a:
            continue
        p, c = s["participant"], s["condition"]
        per = ve.adjustment_periods(s)
        first = per[0][0] if per else None
        reset = T.get("arm_reset_start")
        when = ("before the participant's first adjustment" if first and a < first
                else "between the participant's adjustment periods")
        # the reset (or torque-on) time used as "start pose set"
        pose_set = None
        for r in tl[p]:
            if r["trial_type"] == c and r["event"] == "arm moved to start position" \
                    and "SUCCEEDED" in r["details"] and r["t"] <= a:
                pose_set = r["t"] + timedelta(seconds=float(re.findall(r"after ([\d.]+)s", r["details"])[0]))
        if pose_set is None and s["words"].get("arm_reset_start") == "before_bag":
            pose_set = next((bg[2] for bg in ve.bag_list(p) if bg[0] == c and bg[2] <= a), None)
        times = [t for t in (pose_set, a - timedelta(seconds=0.5), b, first) if t]
        stt = ve.state_at(p, c, times)
        j = {t: (v["j"] if v else None) for t, v in stt.items()}
        ee = {t: (v["ee"] if v else None) for t, v in stt.items()}
        pre_t = a - timedelta(seconds=0.5)
        cm = lambda t: f"{ve.ee_dist_cm(ee.get(t), ve.start_ee(t)):.1f}" if t and ee.get(t) else ""
        dset = ve.pose_dev(j.get(pose_set)) if pose_set else (None, None)
        dpre = ve.pose_dev(j.get(a - timedelta(seconds=0.5)))
        dpost = ve.pose_dev(j.get(b))
        dstart = ve.pose_dev(j.get(first)) if first else (None, None)
        moved = ve.joint_change(j.get(a - timedelta(seconds=0.5)), j.get(b))
        f = lambda d: f"{d[0]:.1f}" if d and d[0] is not None else ""
        ra.append(dict(participant=p, condition=c, side=s["side"],
                       start_pose_set=ve.hms(pose_set), assist=f"{ve.hms(a)}-{ve.hms(b)}",
                       assist_s=round((b - a).total_seconds()) if b else "",
                       when=when, participant_start=ve.hms(first),
                       ee_from_start_before_assist_cm=cm(pre_t),
                       ee_from_start_after_assist_cm=cm(b),
                       ee_moved_during_assist_cm=f"{ve.ee_dist_cm(ee.get(pre_t), ee.get(b)):.1f}" if ee.get(pre_t) and ee.get(b) else "",
                       ee_from_start_at_participant_start_cm=cm(first),
                       dev_when_pose_set_deg=f(dset), dev_before_assist_deg=f(dpre),
                       dev_after_assist_deg=f(dpost),
                       moved_during_assist_deg=f(moved),
                       moved_joint=f"j{moved[1]}" if moved[1] else "",
                       dev_at_participant_start_deg=f(dstart),
                       largest_joint_at_start=f"j{dstart[1]}" if dstart[1] else "",
                       notes=s["row"].get("notes", "").strip()))
    write("researcher_adjustments.csv", ra)

    # baseline: deviation at participant start for side-1 runs without an assist
    base = []
    for s in sides:
        if s["side"] != 1 or s["times"].get("researcher_assist_start") \
                or s["words"].get("arm_reset_start") == "not_reset":
            continue
        t = s["times"].get("video_adj_start")
        if t:
            v = ve.state_at(s["participant"], s["condition"], [t]).get(t)
            if v:
                d = ve.pose_dev(v["j"])[0]
                c_ = ve.ee_dist_cm(v["ee"], ve.start_ee(t))
                base.append(dict(participant=s["participant"], condition=s["condition"],
                                 participant_start=ve.hms(t),
                                 ee_from_start_at_participant_start_cm=f"{c_:.1f}" if c_ is not None else "",
                                 dev_at_participant_start_deg=f"{d:.1f}"))
    write("start_deviation_no_assist.csv", base)

    # ------------------------------------------------------- (3) anomalies
    an = []
    for p in pids:
        for c in ("KT", "Position", "Pose"):
            s1, s2 = by.get((p, c, 1)), by.get((p, c, 2))
            if not s1 or not s2:
                continue
            phases = side_phases(s1, s2)
            ev = [r for r in tl[p] if r["trial_type"] == c]
            raw = []
            # torque-mode state over time (KT never uses torque mode)
            tq, on = [], False
            for r in ev:
                if r["event"] == "torque mode activated":
                    on = True
                elif r["event"] == "torque mode deactivated":
                    on = False
                tq.append((r["t"], on))

            def torque_on(t):
                state = False
                for tt, o in tq:
                    if tt > t:
                        break
                    state = o
                return state
            for r in ev:
                e, d = r["event"], r["details"]
                if e == "arm fault":
                    kind = "arm fault (robot error)"
                elif e == "arm moved to start position" and "SUCCEEDED" not in d:
                    kind = "reset move to start pose failed"
                elif e == "springs auto-disabled":
                    m = re.search(r"between (\S+) and (\S+?)\)", d)
                    kind = "springs auto-disabled (collision check)"
                    d = f"{'self-collision' if 'SELF' in d else 'scene collision'}: {m.group(1)} / {m.group(2)}" if m else d
                elif e == "fail-safe torque disable":
                    kind = "torque disabled: springs off >30 s (fail-safe freeze)"
                elif e == "torque mode deactivated" and d.startswith("torque watchdog") \
                        and "logged as the recorder started" in d:
                    continue  # controller relaunch at bag start, not a freeze
                elif e == "torque mode deactivated" and d.startswith("torque watchdog"):
                    kind = "torque disabled: watchdog (no torque command, freeze)"
                elif e == "gripper opened" and "NOT LOGGED" in d:
                    kind = "gripper opened without a command (surprise open)"
                    d = "inferred from gripper position at torque-mode entry"
                elif e in ("gripper opened", "gripper closed"):
                    kind = "gripper command"
                elif e == "arm commanded move (other target)":
                    kind = "commanded move to another target"
                else:
                    continue
                if kind.startswith(("springs auto-disabled", "torque disabled: springs off")) \
                        and not torque_on(r["t"] - timedelta(seconds=0.05)):
                    kind += " -- torque mode was off, so no effect on the arm"
                raw.append((r["t"], kind, d, e))
            # gripper commands: the block load (open+close before side-1 adjustment)
            # and the release after side 2 are expected; the rest are flagged
            grip = [x for x in raw if x[1] == "gripper command"]
            expected = set()
            pre = [x for x in grip if locate(phases, x[0])[1].startswith("before side-1")]
            opens = [x for x in pre if x[3] == "gripper opened"]
            if opens:
                o = opens[0]
                expected.add(o)
                close = next((x for x in pre if x[3] == "gripper closed" and x[0] > o[0]), None)
                if close:
                    expected.add(close)
            # the block release: the first open after side 2 (later commands are re-grips)
            release = next((x for x in grip if locate(phases, x[0])[1] == "after side 2"
                            and x[3] == "gripper opened"), None)
            if release:
                expected.add(release)
            gripper_only = {sd for sd, s in ((1, s1), (2, s2))
                            if s["row"].get("gripper_only", "").strip().lower() in ("y", "yes")}
            items = []
            for x in raw:
                if x in expected:
                    continue
                kind = x[1]
                if kind == "gripper command":
                    side, _ = locate(phases, x[0])
                    kind = ("gripper command: participant-requested re-orientation (gripper-only side)"
                            if side in gripper_only else "gripper command: extra open/close (re-grip / handoff)")
                    d = x[3].replace("gripper ", "")
                else:
                    d = x[2]
                items.append((x[0], kind, d))
            # group repeated events of a kind into episodes
            items.sort()
            episodes = []
            for t, kind, d in items:
                last = next((e for e in reversed(episodes) if e["kind"] == kind), None)
                if last and (t - last["t1"]).total_seconds() <= GROUP_S:
                    last["t1"] = t
                    last["n"] += 1
                    if d not in last["d"]:
                        last["d"].append(d)
                else:
                    episodes.append(dict(t0=t, t1=t, kind=kind, n=1, d=[d]))
            for e in episodes:
                side, phase = locate(phases, e["t0"])
                an.append(dict(participant=p, condition=c, side=side, phase=phase,
                               time=ve.hms(e["t0"]) + (f"-{ve.hms(e['t1'])}" if e["t1"] != e["t0"] else ""),
                               source="bag", category=e["kind"], count=e["n"],
                               details="; ".join(e["d"])[:300]))
            # video notes and coded flags
            for s in (s1, s2):
                note = s["row"].get("notes", "").strip()
                if note:
                    an.append(dict(participant=p, condition=c, side=s["side"], phase="",
                                   time="", source="video", category="video note",
                                   count="", details=note))
                h = s["row"].get("hands_on_during_trial", "").strip()
                if h and not h.lower().startswith("no"):
                    an.append(dict(participant=p, condition=c, side=s["side"],
                                   phase=f"side-{s['side']} drawing", time="", source="video",
                                   category="hands on the robot during drawing", count="", details=h))
                elif h.lower().startswith("no - frozen"):
                    an.append(dict(participant=p, condition=c, side=s["side"],
                                   phase=f"side-{s['side']} drawing", time="", source="video",
                                   category="arm frozen during drawing (freeze request)", count="", details=h))
    order = {"KT": 0, "Position": 1, "Pose": 2}
    an.sort(key=lambda r: (r["participant"], order[r["condition"]], str(r["side"]), r["time"]))
    write("procedure_anomalies.csv", an)

    write("coding_issues.csv", [dict(participant=a, condition=b, side=c, issue=d)
                                for a, b, c, d in coding_issues(sides)])


def write(name, rows):
    path = os.path.join(OUT, name)
    if not rows:
        open(path, "w").close()
        print(f"{name}: 0 rows")
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{name}: {len(rows)} rows")


if __name__ == "__main__":
    main()
