#!/usr/bin/env python3
"""Build a per-participant event timeline CSV from the de-identified study bags.

Reads $CQHRI_DATA/rosbags_novideo/ (default ~/Dropbox/Research/CQHRI/deidentified_study_data)/<pid>/<condition>_<timestamp>/
(made by strip_video_from_bags.py). All bags for a participant are merged into
one chronological timeline.

Events:
  rosbag started / rosbag ended      bag metadata start/end
  arm moved to start position         /gen3_torque_control/move_status MOVING whose
                                      target (from /rosout) matches the study start pose
  arm commanded move (other target)   a commanded move to anything else
  torque mode activated/deactivated   /gen3_torque_control/status ENABLED<->DISABLED
  gripper opened / gripper closed     gen3_torque_node "Gripper command: ..." log
  arm fault                           gen3_torque_node fault log lines
  arm moved with buttons              any joint moves > 5 deg from where it was
                                      while torque mode is off and no commanded move
                                      is in progress (see detect_button_moves)

Usage:
    source /opt/ros/kilted/setup.bash
    python3 build_bag_timeline.py 8            # -> timelines/p8_timeline.csv
    python3 build_bag_timeline.py              # every participant folder
"""
import argparse
import csv
import math
import os
import re
from datetime import datetime

import numpy as np
import rosbag2_py
import yaml
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message

DATA = os.path.expanduser(os.environ.get(
    "CQHRI_DATA", "~/Dropbox/Research/CQHRI/deidentified_study_data"))
DEFAULT_SRC = os.path.join(DATA, "rosbags_novideo")
DEFAULT_DST = os.path.join(DATA, "timelines")
START_POSE_YAML = os.path.join(DATA, "springcontroller_ui_study_start.yaml")

STATUS = "/gen3_torque_control/status"
MOVE = "/gen3_torque_control/move_status"
JOINTS = "/kinova/joint_states_lowlevel"
ROSOUT = "/rosout"
SPRING_FORCES = "/virtual_spring_node/spring_forces"

BUTTON_MOVE_DEG = 5.0        # the user's threshold
MOTION_SPEED_DEG_S = 3.0     # a joint moving faster than this counts as "in motion"
MERGE_GAP_S = 0.75           # motion bursts closer than this are one movement
POST_COMMAND_GUARD_S = 0.5   # ignore this long after a commanded move / torque-off
START_POSE_TOL_DEG = 1.0
# start pose used on 2026-09-05 (p1-p4), before springcontroller_ui_study_start.yaml
# was re-saved on 09-06 -- only j1 differs
OLD_START_POSE_DEG = [63.9365, 68.7546, -70.6080, 75.8835, -155.0502, -110.5705, 56.0363]
FAULT_GROUP_S = 1.0
GRIPPER_OPEN_BELOW = 10.0   # gripper position (0-100) below this = open

# Torque-mode motion episodes (Pose / Position). Kinematics are computed on a
# 100 Hz resampled signal, each derivative smoothed with a 50 ms moving average;
# speed/accel/jerk are vector norms over the joints considered (deg/s, deg/s^2, deg/s^3).
TORQUE_MOTION_SPEED_DEG_S = 3.0  # joints "moving" above this speed
QUIET_BEFORE_S = 2.0             # stillness needed before motion for it to be a new episode
                                 # (shorter pauses are merged into the ongoing episode)
SPRING_UPDATE_WINDOW_S = 1.0     # target update this close before motion = spring repositioning
TORQUE_MOVE_DEG = 5.0            # episodes where no joint moves more than this are ignored
ENABLE_SETTLE_S = 1.0            # skip the switching transient right after torque-on
# joints (0-based) left out of torque-mode motion detection, per condition:
# in Position, j7 only has a damper and turns gently all the time.
IGNORE_JOINTS = {"Position": [6]}

TRIAL_TYPES = {"kt": "KT", "pose": "Pose", "position": "Position"}


def fmt(ns):
    return datetime.fromtimestamp(ns / 1e9).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]


def trial_type(bag_name):
    if "interview" in bag_name.lower():
        return "Interview"
    return TRIAL_TYPES.get(bag_name.split("_")[0].lower(), bag_name.split("_")[0])


def bag_start_ns(path):
    st = rosbag2_py.Info().read_metadata(path, "mcap").starting_time
    return st.nanoseconds if hasattr(st, "nanoseconds") else 0


def load_start_pose():
    with open(START_POSE_YAML) as f:
        return np.degrees(np.array(yaml.safe_load(f)["joint_angles"]))


def read_bag(path):
    info = rosbag2_py.Info().read_metadata(path, "mcap")
    start = info.starting_time.nanoseconds if hasattr(info.starting_time, "nanoseconds") else None
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=path, storage_id="mcap"),
                rosbag2_py.ConverterOptions("", ""))
    types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    wanted = [t for t in (STATUS, MOVE, JOINTS, ROSOUT, SPRING_FORCES) if t in types]
    reader.set_filter(rosbag2_py.StorageFilter(topics=wanted))
    classes = {t: get_message(types[t]) for t in wanted}

    status, move, logs, jt, jq, st, se = [], [], [], [], [], [], []
    first = last = None
    while reader.has_next():
        topic, data, stamp = reader.read_next()[:3]
        first = stamp if first is None else first
        last = stamp
        msg = deserialize_message(data, classes[topic])
        if topic == JOINTS:
            jt.append(stamp)
            jq.append(msg.position[:7])
        elif topic == STATUS:
            if not status or status[-1][1] != msg.data:
                status.append((stamp, msg.data))
        elif topic == SPRING_FORCES:
            # spring "error": summed force/moment magnitude of the position/pose
            # springs (joint dampers excluded); NaN when no spring is active
            sp = [x for x in msg.springs if x.kind != "torque"]
            st.append(stamp)
            se.append(sum(abs(x.magnitude) + abs(x.position_force_magnitude) for x in sp)
                      if sp else np.nan)
        elif topic == MOVE:
            move.append((stamp, msg.data))
        else:
            logs.append((stamp, msg.name, msg.level, msg.msg))
    dur = info.duration.nanoseconds if hasattr(info.duration, "nanoseconds") else None
    bag_start = start if start is not None else first
    bag_end = bag_start + dur if (start is not None and dur is not None) else last
    return dict(start=bag_start, end=bag_end, status=status, move=move, logs=logs,
                jt=np.array(jt, dtype=np.int64), jq=np.array(jq, dtype=float),
                st=np.array(st, dtype=np.int64), se=np.array(se, dtype=float))


def torque_intervals(status, bag_end):
    """[(t0, t1)] while torque mode is ENABLED."""
    out, on = [], None
    for t, s in status:
        if s == "ENABLED" and on is None:
            on = t
        elif s != "ENABLED" and on is not None:
            out.append((on, t)); on = None
    if on is not None:
        out.append((on, bag_end))
    return out


def commanded_moves(move, logs, bag_end):
    """[(t_start, t_end, result, target_deg or None, log_text)]"""
    out, cur = [], None
    for t, s in move:
        if s == "MOVING" and cur is None:
            cur = t
        elif s != "MOVING" and cur is not None:
            out.append([cur, t, s]); cur = None
    if cur is not None:
        out.append([cur, bag_end, "still moving at bag end"])
    res = []
    for t0, t1, result in out:
        target, text = None, ""
        for lt, name, _, m in logs:
            if name == "gen3_torque_node" and abs(lt - t0) < 0.5e9 and m.startswith("Moving to"):
                text = m
                nums = re.findall(r"-?\d+\.\d+", m)
                if "joint angles" in m and len(nums) >= 7:
                    target = np.array([float(x) for x in nums[:7]])
                break
        res.append((t0, t1, result, target, text))
    return res


def angle_match(a, b, tol):
    d = (a - b + 180.0) % 360.0 - 180.0
    return np.all(np.abs(d) <= tol)


def detect_button_moves(jt, jq, blocked):
    """Movements of > BUTTON_MOVE_DEG in any joint while not blocked.

    blocked: list of (t0, t1) ns intervals when torque mode is on or a commanded
    move is running (plus guard). Returns [(t0, t1, joint_idx, max_deg)].
    """
    if len(jt) < 2:
        return []
    q = np.degrees(np.unwrap(jq, axis=0))
    ok = np.ones(len(jt), bool)
    for b0, b1 in blocked:
        ok &= ~((jt >= b0) & (jt <= b1))
    dt = np.diff(jt) / 1e9
    dt[dt <= 0] = 1e-3
    speed = np.max(np.abs(np.diff(q, axis=0)), axis=1) / dt
    moving = np.zeros(len(jt), bool)
    moving[1:] = speed > MOTION_SPEED_DEG_S
    moving &= ok

    # contiguous runs of motion, merged across short pauses, never across a block
    runs, i, n = [], 0, len(jt)
    while i < n:
        if not moving[i]:
            i += 1; continue
        j = i
        while j + 1 < n and moving[j + 1]:
            j += 1
        if runs and (jt[i] - jt[runs[-1][1]]) / 1e9 < MERGE_GAP_S and ok[runs[-1][1]:i + 1].all():
            runs[-1][1] = j
        else:
            runs.append([i, j])
        i = j + 1

    out = []
    for i, j in runs:
        i0 = max(i - 1, 0) if ok[max(i - 1, 0)] else i  # position just before motion
        disp = np.abs(q[i0:j + 1] - q[i0])
        peak = disp.max(axis=0)
        if peak.max() > BUTTON_MOVE_DEG:
            out.append((jt[i0], jt[j], int(peak.argmax()), float(peak.max()),
                        [k for k in range(7) if peak[k] > BUTTON_MOVE_DEG]))
    return out


def torque_motion_episodes(jt, jq, intervals, bag_end, ignore):
    """Motion episodes while torque mode is on.

    Returns dicts with t0, t1 (ns), kind, quiet_before (s), peak v/a/j, per-joint
    excursion (deg) and whether the episode ran until torque turned off.
    """
    if len(jt) < 10:
        return []
    use = [k for k in range(7) if k not in ignore]
    tq = np.degrees(np.unwrap(jq, axis=0))[:, use]
    ts = (jt - jt[0]) / 1e9
    out = []
    for a, c in intervals:
        g0 = (a - jt[0]) / 1e9 + ENABLE_SETTLE_S
        g1 = (min(c, bag_end) - jt[0]) / 1e9
        if g1 - g0 < 0.5:
            continue
        g = np.arange(g0, g1, 0.01)
        q = np.stack([np.interp(g, ts, tq[:, k]) for k in range(len(use))], 1)
        w = np.ones(5) / 5
        # edge-padded so the segment boundaries don't produce fake spikes
        sm = lambda x: np.stack([np.convolve(np.pad(x[:, k], 2, mode="edge"), w, "valid")
                                 for k in range(x.shape[1])], 1)
        V = np.gradient(sm(q), 0.01, axis=0)
        A = np.gradient(sm(V), 0.01, axis=0)
        J = np.gradient(sm(A), 0.01, axis=0)
        sp, ac, jk = (np.linalg.norm(x, axis=1) for x in (V, A, J))
        idx = np.flatnonzero(sp > TORQUE_MOTION_SPEED_DEG_S)
        if not len(idx):
            continue
        runs = [[idx[0], idx[0]]]
        for i in idx[1:]:
            if (i - runs[-1][1]) * 0.01 < QUIET_BEFORE_S:
                runs[-1][1] = i
            else:
                runs.append([i, i])
        prev_end = 0
        for n, (i, j) in enumerate(runs):
            quiet = (i - prev_end) * 0.01
            prev_end = j
            exc = np.abs(q[i:j + 1] - q[i]).max(axis=0)
            pa = float(ac[i:j + 1].max())
            if n == 0 and quiet < QUIET_BEFORE_S:  # motion already going at torque-on
                kind = "torque-mode motion after activation"
            elif exc.max() > TORQUE_MOVE_DEG:
                kind = "torque-mode motion onset"
            else:
                continue
            to_ns = lambda x: jt[0] + int(round(x * 1e9))
            out.append(dict(t0=to_ns(g[i]), t1=to_ns(g[j]), kind=kind, quiet=quiet,
                            v=float(sp[i:j + 1].max()), a=pa, j=float(jk[i:j + 1].max()),
                            exc={use[k] + 1: float(exc[k]) for k in range(len(use))},
                            until_off=(j >= len(g) - 2)))
    return out


def motion_driver(st, se, t0, t1, kind, spring_updates, springs_enabled):
    """Who started a torque-mode motion episode.

    The springs are a smooth function of the arm's state, so they cannot start
    the arm moving from rest on their own; something has to change their pull:
    torque turning on, springs being (re-)enabled, or a spring target update.
    An onset after stillness with none of those triggers was started by a person.
    The spring error over the episode (falls when springs pull the arm toward
    target, rises when it is pulled away) is reported as supporting detail only:
    a person pushing the arm toward the target also makes it fall.
    """
    m = (st >= t0) & (st <= t1)
    e = se[m]
    springs_off = m.any() and np.isnan(e[0])
    why = "springs off (auto-disabled)" if springs_off else "no spring data"
    if m.any() and not springs_off:
        if np.isnan(e).any():
            e = e[:int(np.argmax(np.isnan(e)))]
            tail = "; springs auto-disabled partway through"
        else:
            tail = ""
        rise = float(np.max(e - np.minimum.accumulate(e)))
        fall = float(np.max(np.maximum.accumulate(e) - e))
        why = f"spring error {e[0]:.1f}->{e[-1]:.1f} (max rise {rise:.1f}, max fall {fall:.1f}){tail}"

    if any(0 <= (t0 - u) / 1e9 <= SPRING_UPDATE_WINDOW_S for u in spring_updates):
        return "spring repositioning", "trigger: spring target update; " + why
    if kind == "torque-mode motion after activation":
        if springs_off:
            return "unclear driver", "right after torque on with springs off; " + why
        return "spring-driven", "trigger: torque on; " + why
    if any(0 <= (t0 - u) / 1e9 <= 2.0 for u in springs_enabled):
        return "spring-driven", "trigger: springs re-enabled; " + why
    return "hands-on", "no spring trigger -- started from rest by a person; " + why


def bag_events(pid, bag_dir, start_pose, grip_state):
    name = os.path.basename(bag_dir.rstrip("/"))
    tt = trial_type(name)
    b = read_bag(bag_dir)
    ev = []

    def add(t, event, details=""):
        ev.append((t, dict(participant=pid, trial_type=tt, event=event, notes="",
                           datetime=fmt(t), details=details, bag=name)))

    add(b["start"], "rosbag started")
    add(b["end"], "rosbag ended")

    # gripper: logged commands, plus changes inferred from the gripper position
    # gen3_torque_node logs each time torque mode turns on (the gripper can only
    # move while torque mode is off, and not every open/close is logged).
    grip = []
    status_iter = list(b["status"])
    for t, node, lvl, m in b["logs"]:
        if node != "gen3_torque_node":
            continue
        if m.startswith("Gripper command:"):
            opening = "opening" in m
            grip.append(t)
            add(t, "gripper opened" if opening else "gripper closed")
            grip_state.update(state="open" if opening else "closed", t=t, src="logged command")
        elif m.startswith("Gripper feedback at torque-mode entry"):
            mm = re.search(r"position=(-?[\d.]+)", m)
            if not mm:
                continue
            pos = float(mm.group(1))
            now = "open" if pos < GRIPPER_OPEN_BELOW else "closed"
            if grip_state.get("state") and now != grip_state["state"]:
                # most recent torque-off before this reading bounds the window
                offs = [st for st, s in status_iter if s != "ENABLED" and st < t]
                lo = max(grip_state["t"], offs[-1] if offs else b["start"]) if offs else grip_state["t"]
                add(t, f"gripper {'opened' if now == 'open' else 'closed'}",
                    f"NOT LOGGED -- inferred: gripper read {pos:.1f}/100 at torque-mode "
                    f"entry but was last {grip_state['state']} ({grip_state['src']} at "
                    f"{fmt(grip_state['t'])[11:]}); happened between {fmt(lo)[11:]} and "
                    f"{fmt(t)[11:]}, time shown is when it was detected")
            grip_state.update(state=now, t=t, src=f"position {pos:.1f} read")

    def near_grip(t, before, after):
        return any(-before <= (g - t) / 1e9 <= after for g in grip)

    # torque mode transitions
    prev = None
    for t, s in b["status"]:
        if prev is not None and s != prev:
            if s == "ENABLED":
                d = "automatic re-enable after gripper command" if near_grip(t, 4.0, 0) else ""
                add(t, "torque mode activated", d)
            elif prev == "ENABLED":
                d = "automatic disable for gripper command" if near_grip(t, 0, 0.5) else ""
                add(t, "torque mode deactivated", d)
        prev = s

    # faults (group the burst of log lines one fault produces)
    last_fault = None
    for t, node, lvl, m in b["logs"]:
        if node == "gen3_torque_node" and lvl >= 30 and re.search(r"fault", m, re.I) \
                and "ClearFaults" not in m:
            if last_fault is not None and (t - last_fault[0]) / 1e9 < FAULT_GROUP_S:
                last_fault[1]["details"] += " | " + m
            else:
                add(t, "arm fault", m)
                last_fault = (t, ev[-1][1])
        elif node == "gen3_torque_node" and "No torque command received" in m:
            add(t, "torque mode deactivated", "torque watchdog: " + m + " (controller "
                "relaunched for this condition; logged as the recorder started)")

    # commanded moves
    moves = commanded_moves(b["move"], b["logs"], b["end"])
    for t0, t1, result, target, text in moves:
        dur = (t1 - t0) / 1e9
        if target is not None and (angle_match(target, start_pose, START_POSE_TOL_DEG) or
                                   angle_match(target, np.array(OLD_START_POSE_DEG), START_POSE_TOL_DEG)):
            add(t0, "arm moved to start position", f"{result} after {dur:.1f}s")
        else:
            add(t0, "arm commanded move (other target)", f"{result} after {dur:.1f}s; {text}")

    # buttons: blocked while torque on, during commanded moves, and a short guard after
    g = int(POST_COMMAND_GUARD_S * 1e9)
    blocked = [(a, c + g) for a, c in torque_intervals(b["status"], b["end"])]
    blocked += [(t0, t1 + g) for t0, t1, *_ in moves]
    for t0, t1, j, deg, joints in detect_button_moves(b["jt"], b["jq"], blocked):
        js = ", ".join(f"j{k + 1}" for k in joints)
        add(t0, "arm moved with buttons",
            f"until {fmt(t1)[11:]} ({(t1 - t0) / 1e9:.1f}s); largest change j{j + 1} "
            f"{deg:.1f} deg; joints >5 deg: {js}")

    # spring target changes and spring auto-disable / re-enable (virtual_spring_node)
    spring_updates, springs_enabled = [], []
    for t, node, lvl, m in b["logs"]:
        if node != "virtual_spring_node":
            continue
        if re.match(r"(Joint |Pose )?[Ss]pring '.*' updated", m):
            spring_updates.append(t)
            add(t, "spring target updated", m)
        elif m.startswith("Springs disabled"):
            add(t, "springs auto-disabled", m)
        elif m.startswith("Springs enabled"):
            springs_enabled.append(t)
            add(t, "springs enabled", m)
        elif m.startswith("Fail-safe") and "torque disable result" not in m:
            add(t, "fail-safe torque disable", m)

    # torque-mode motion episodes; metrics go in their own columns on the start row
    if tt in ("Pose", "Position"):
        ignore = IGNORE_JOINTS.get(tt, [])
        ign = f"; j{', j'.join(str(k + 1) for k in ignore)} ignored" if ignore else ""
        for e in torque_motion_episodes(b["jt"], b["jq"], torque_intervals(b["status"], b["end"]),
                                        b["end"], ignore):
            big = ", ".join(f"j{k} {v:.0f}" for k, v in e["exc"].items() if v > TORQUE_MOVE_DEG) or "none"
            near = [u for u in spring_updates if abs(u - e["t0"]) < 2e9]
            d = f"until {fmt(e['t1'])[11:]}; joint excursion >5 deg: {big}{ign}"
            if near:
                d += f"; spring target updated at {fmt(near[0])[11:]}"
            driver, why = motion_driver(b["st"], b["se"], e["t0"], e["t1"], e["kind"],
                                        spring_updates, springs_enabled)
            add(e["t0"], f"{driver} motion start", f"{why}; {d}")
            ev[-1][1].update({
                "duration_s": f"{(e['t1'] - e['t0']) / 1e9:.2f}",
                "still_before_s": f"{e['quiet']:.2f}",
                "peak_speed_deg_s": f"{e['v']:.1f}",
                "peak_accel_deg_s2": f"{e['a']:.1f}",
                "peak_jerk_deg_s3": f"{e['j']:.0f}",
                "max_joint_excursion_deg": f"{max(e['exc'].values()):.1f}",
            })
            add(e["t1"], f"{driver} motion end",
                "ended when torque mode turned off" if e["until_off"] else "")

    # joint positions (deg) at every event: last joint sample at or before it
    if len(b["jt"]):
        deg = (np.degrees(b["jq"]) + 180.0) % 360.0 - 180.0
        for t, row in ev:
            i = int(np.clip(np.searchsorted(b["jt"], t, "right") - 1, 0, len(b["jt"]) - 1))
            for k in range(7):
                row[f"j{k + 1}_deg"] = f"{deg[i, k]:.2f}"
    return ev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("participants", nargs="*")
    ap.add_argument("--src", default=DEFAULT_SRC)
    ap.add_argument("--dst", default=DEFAULT_DST)
    args = ap.parse_args()
    start_pose = load_start_pose()
    pids = args.participants or sorted(
        (d for d in os.listdir(args.src) if d.isdigit()), key=int)
    os.makedirs(args.dst, exist_ok=True)
    cols = ["participant", "trial_type", "event", "notes", "datetime", "details",
            "duration_s", "still_before_s", "peak_speed_deg_s", "peak_accel_deg_s2",
            "peak_jerk_deg_s3", "max_joint_excursion_deg",
            *[f"j{k}_deg" for k in range(1, 8)], "bag"]
    for pid in pids:
        pdir = os.path.join(args.src, pid)
        ev, grip_state = [], {}
        bags = [os.path.join(pdir, n) for n in os.listdir(pdir)
                if os.path.isdir(os.path.join(pdir, n))]
        for path in sorted(bags, key=bag_start_ns):  # chronological, so gripper state carries over
            ev += bag_events(pid, path, start_pose, grip_state)
        ev.sort(key=lambda e: e[0])
        out = os.path.join(args.dst, f"p{pid}_timeline.csv")
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            for _, row in ev:
                w.writerow(row)
        print(f"p{pid}: {len(ev)} events -> {out}")


if __name__ == "__main__":
    main()
