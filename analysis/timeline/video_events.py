"""Shared helpers: read video_coded_times.csv into timed events, sample joint
angles from the de-identified bags, and measure distance from the study start pose.

Used by add_video_events.py (merges the video events into timelines/) and
procedure_summary.py (reset / researcher-adjustment / anomaly summaries).
Needs ROS 2 for the bag reads:  source /opt/ros/kilted/setup.bash
"""
import bisect
import csv
import math
import os
import re
from datetime import datetime, timedelta

HERE = os.path.dirname(os.path.abspath(__file__))
# Study data folder (de-identified): set CQHRI_DATA to override.
DATA = os.path.expanduser(os.environ.get(
    "CQHRI_DATA", "~/Dropbox/Research/CQHRI/deidentified_study_data"))
OUTDIR = os.path.join(DATA, "timeline_tools")  # where the CSV reports are written
VIDEO_CSV = os.path.join(DATA, "video_coded_times.csv")
TIMELINES = os.path.join(DATA, "timelines")
BAGS = os.path.join(DATA, "rosbags_novideo")
JOINTS = "/kinova/joint_states_lowlevel"
EE = "/gen3_torque_control/ee_pose"

NEW_POSE = [math.degrees(x) for x in [1.0059, 1.2001, -1.2323, 1.3244, -2.7061, -1.9298, 0.9780]]
OLD_POSE = [63.9365, 68.7546, -70.6080, 75.8835, -155.0502, -110.5705, 56.0363]  # Sep 5 (p1-p4)
COND = {"kt": "KT", "pose": "Pose", "position": "Position"}

# column -> event name in the timeline
TIME_COLS = [
    ("arm_reset_start", "video: arm reset start"),
    ("video_arm_motion_start", "video: arm motion start"),
    ("video_arm_motion_end", "video: arm motion end"),
    ("researcher_assist_start", "video: researcher assist start"),
    ("researcher_assist_end", "video: researcher assist end"),
    ("video_adj_start", "video: adjustment start"),
    ("video_adj_end", "video: adjustment end"),
    ("video_adj_start_2", "video: adjustment start"),
    ("video_adj_end_2", "video: adjustment end"),
    ("video_adj_start_3", "video: adjustment start"),
    ("video_adj_end_3", "video: adjustment end"),
    ("video_trial_start", "video: trial start"),
    ("video_trial_end", "video: trial end"),
]
NON_TIME = {"", "-", "—", "n/a", "na"}
WORD_VALUES = {"before_bag", "not_reset"}

TIME_RE = re.compile(r"^(\d{1,2}):(\d{2}):(\d{2})(\.\d+)?$")


def wrap(d):
    return abs((d + 180) % 360 - 180)


def pose_dev(j):
    """(max abs joint difference from the start pose in deg, joint number), using
    whichever preset (Sep 5 or Sep 6) is closer."""
    if j is None:
        return None, None
    best = None
    for pose in (NEW_POSE, OLD_POSE):
        diffs = [wrap(a - b) for a, b in zip(j, pose)]
        m = max(diffs)
        if best is None or m < best[0]:
            best = (m, diffs.index(m) + 1)
    return best


def joint_change(a, b):
    """(max abs joint difference between two joint vectors, joint number)."""
    if a is None or b is None:
        return None, None
    diffs = [wrap(x - y) for x, y in zip(a, b)]
    m = max(diffs)
    return m, diffs.index(m) + 1


def parse_time(value, date):
    """Return (datetime or None, problem text or None, word value or None)."""
    v = (value or "").strip()
    if v.lower() in NON_TIME:
        return None, None, None
    if v in WORD_VALUES:
        return None, None, v
    try:
        return datetime.fromisoformat(v), None, None
    except ValueError:
        pass
    m = TIME_RE.match(v)
    if m:
        h, mi, s, frac = m.groups()
        t = datetime(date.year, date.month, date.day, int(h), int(mi), int(s))
        if frac:
            t += timedelta(seconds=float(frac))
        return t, None, None
    return None, f"unparsable time {v!r}", None


def load_video():
    """List of side dicts: participant (int), condition, side (int), raw row,
    times {col: datetime}, words {col: word}, problems [text]."""
    sides = []
    for r in csv.DictReader(open(VIDEO_CSV, newline="")):
        date = datetime.fromisoformat(r["logged_adj_start"].strip())
        times, words, problems = {}, {}, []
        for col, _ in TIME_COLS:
            t, prob, word = parse_time(r.get(col, ""), date)
            if t:
                times[col] = t
            if word:
                words[col] = word
            if prob:
                problems.append(f"{col}: {prob}")
        sides.append(dict(participant=int(r["participant"]), condition=r["condition"],
                          side=int(r["side"]), row=r, times=times, words=words,
                          problems=problems))
    return sides


def adjustment_periods(s):
    out = []
    for suf in ("", "_2", "_3"):
        a, b = s["times"].get(f"video_adj_start{suf}"), s["times"].get(f"video_adj_end{suf}")
        if a:
            out.append((a, b))
    return out


# ---------------------------------------------------------------- bags
_bag_cache = {}


def bag_list(pid):
    """[(condition, bag_dir, start datetime, end datetime)] for a participant."""
    if pid in _bag_cache:
        return _bag_cache[pid]
    import rosbag2_py
    pdir = os.path.join(BAGS, str(pid))
    out = []
    for name in os.listdir(pdir):
        path = os.path.join(pdir, name)
        if not os.path.isdir(path):
            continue
        cond = COND.get(name.split("_")[0].lower())
        if cond is None:
            continue
        info = rosbag2_py.Info().read_metadata(path, "mcap")
        st = info.starting_time.nanoseconds
        out.append((cond, path, datetime.fromtimestamp(st / 1e9),
                    datetime.fromtimestamp((st + info.duration.nanoseconds) / 1e9)))
    out.sort(key=lambda b: b[2])
    _bag_cache[pid] = out
    return out


def find_bag(pid, cond, t):
    for c, path, a, b in bag_list(pid):
        if c == cond and a <= t <= b:
            return path
    return None


def sample_state(path, times):
    """{t: {"j": [7 joint angles, deg], "ee": (x, y, z) in m} or None} for each
    datetime in times: the first joint-state and ee_pose messages at or after t
    (None if there is none within 1 s)."""
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message

    want = sorted(set(times))
    ns = [int(t.timestamp() * 1e9) for t in want]
    out = {t: None for t in want}
    if not want:
        return out
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=path, storage_id="mcap"),
                rosbag2_py.ConverterOptions("", ""))
    types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    topics = [t for t in (JOINTS, EE) if t in types]
    if JOINTS not in topics:
        return out
    cls = {t: get_message(types[t]) for t in topics}
    reader.set_filter(rosbag2_py.StorageFilter(topics=topics))
    idx = {t: 0 for t in topics}
    res = {t: {} for t in topics}
    while reader.has_next() and any(idx[t] < len(ns) for t in topics):
        topic, data, stamp = reader.read_next()[:3]
        i = idx[topic]
        if i >= len(ns) or stamp < ns[i]:
            continue
        msg = None
        while i < len(ns) and stamp >= ns[i]:
            if stamp - ns[i] <= 1_000_000_000:
                if msg is None:
                    msg = deserialize_message(data, cls[topic])
                res[topic][want[i]] = ([math.degrees(x) for x in msg.position[:7]]
                                       if topic == JOINTS else
                                       (msg.point.x, msg.point.y, msg.point.z))
            i += 1
        idx[topic] = i
    for t in want:
        if t in res[JOINTS]:
            out[t] = {"j": res[JOINTS][t], "ee": fk(res[JOINTS][t]),
                      "ee_topic": res.get(EE, {}).get(t)}
    return out


def state_at(pid, cond, times):
    """{t: {"j": joints, "ee": xyz} or None} for times in one participant's condition."""
    by_bag = {}
    for t in times:
        by_bag.setdefault(find_bag(pid, cond, t), []).append(t)
    out = {}
    for path, ts in by_bag.items():
        if path is None:
            out.update({t: None for t in ts})
        else:
            out.update(sample_state(path, ts))
    return out


def ee_dist_cm(a, b):
    if a is None or b is None:
        return None
    return 100 * math.dist(a, b)


def joints_at(pid, cond, times):
    """{t: joints or None} for times in one participant's condition (any bag)."""
    return {t: (v["j"] if v else None) for t, v in state_at(pid, cond, times).items()}


def fmt(t):
    return t.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]


def hms(t):
    return t.strftime("%H:%M:%S") if t else ""



# Kinova Gen3 7-DoF classical DH parameters (Gen3 user guide). TOOL_M is the
# extra offset along the last axis that reproduces /gen3_torque_control/ee_pose
# when that topic is live (torque mode off): fitted on 90 KT samples (p7, p10,
# p21), mean error 0.3 cm. ee_pose itself is not used: it is frozen while torque
# mode is on.
TOOL_M = 0.124
_DH = [(math.pi / 2, -(0.1564 + 0.1284)), (math.pi / 2, -(0.0054 + 0.0064)),
       (math.pi / 2, -(0.2104 + 0.2104)), (math.pi / 2, -(0.0064 + 0.0064)),
       (math.pi / 2, -(0.2084 + 0.1059)), (math.pi / 2, 0.0),
       (math.pi, -(0.1059 + 0.0615 + TOOL_M))]


def _dh(alpha, d, th):
    ca, sa, ct, st = math.cos(alpha), math.sin(alpha), math.cos(th), math.sin(th)
    return [[ct, -st * ca, st * sa, 0.0], [st, ct * ca, -ct * sa, 0.0],
            [0.0, sa, ca, d], [0.0, 0.0, 0.0, 1.0]]


def _mul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(4)) for j in range(4)] for i in range(4)]


def fk(joints_deg):
    """End-effector (tool) position in the base frame, m, from joint angles in deg."""
    if joints_deg is None:
        return None
    T = _dh(math.pi, 0.0, 0.0)
    for k, (alpha, d) in enumerate(_DH):
        T = _mul(T, _dh(alpha, d, math.radians(joints_deg[k]) + (math.pi if k else 0.0)))
    return (T[0][3], T[1][3], T[2][3])


def start_ee(t):
    """Tool position at the study start pose used on t's date (Sep 5 preset or later)."""
    return fk(OLD_POSE if t.date() == datetime(2026, 9, 5).date() else NEW_POSE)
