#!/usr/bin/env python3
"""
impedance_id.py -- measure a robot's own impedance at the tip (step 1 of
the CQimpedance plan) and find its stable spring range (step 2), from
rosbags. Gen2, Gen3 and UR3e.

Only reads bags: starts no ROS nodes and publishes nothing.

Three commands, in the order you use them:

  overview BAG --robot R [--out DIR]
      Plots tip motion over time and drafts a segments CSV with one row
      per burst of motion it finds. Fill in `test` (and force_n for gauge
      tests), check start/end against the plot, delete non-test rows.
      Labels published on /impedance_id/label just before each test
      (std_msgs/String, e.g. "pull 5N +x", "stability K80 D2") pre-fill
      test / force_n / k_test / d_test / notes for the burst they precede.

  fit SEGMENTS.csv [--out DIR]
      Fits every labeled segment. Writes DIR/results.csv and one check
      plot per segment in DIR/plots/ (look at these: a bad fit gives
      confident-looking numbers).

  summary DIR/results.csv [--out DIR]
      Step-1 table per robot x pose x axis (M, b, Fc, Fs, F_bias, plus
      the UR3e F/T cross-check) and the step-2 table (K_max per D vs.
      the passivity prediction).

Segments CSV columns (one row per test; extra columns are kept).
Required -- overview fills all but `test`:
  bag      bag folder (absolute, ~, or relative to the CSV's folder)
  robot    gen2 | gen3 | ur3e
  test     drift | breakaway | pull | oscillation | stability
  start, end   seconds since the bag's first joint state (overview's time axis)
Only when needed (blank = worked out from the bag):
  force_n  force-gauge reading (N): breakaway peak, or the steady pull force.
           Needed for breakaway/pull on Gen2/Gen3 unless the spring balance
           was recorded (the UR3e's wrist sensor measures it). Overrides both.
  k_test   test spring stiffness (N/m), oscillation/stability. Blank = read
           from /virtual_spring_node/spring_states when the bag has it.
  d_test   test spring damping (N*s/m). Blank = from spring_states, else 0.
  pose     a name for the test pose. Blank = grouped automatically by the
           joint angles at the segment's start (P1, P2, ...).
  axis     x | y | z | auto | ux,uy,uz (base frame). Blank/auto = the
           direction the tip mainly moved.
  notes    free text

The tests (see PLAN_steps1-3.md):
  drift        springs off, let go, hands off. Gives initial acceleration
               a0 (F_bias = M*a0 + Fc) and the terminal drift speed.
  breakaway    pull with slowly rising force until it moves. Fs = gauge
               peak (force_n), the spring balance, or the UR3e wrist sensor.
  pull         steady pull at one force; several at different forces give
               b (slope) and Fc (intercept) of force vs. speed.
  oscillation  one soft test spring (k_test), displace ~3 cm, release.
               M = k/wn^2, b = 2*zeta*sqrt(k*M) - d_test. No force sensor needed.
  stability    step-2 sweep point (k_test, d_test): displace ~2 cm, release.
               Settled / chatter / unstable.

Every segment should END with ~1 s hands-off: on the UR3e that stretch
is used to zero the wrist sensor (--tare-s).

UR3e wrist sensor: when the wrench topic is in the bag, every segment also
gets a direct fit of M, b, Fc, F_bias from measured force (columns ft_*).
That's the reference the force-free oscillation method is checked
against. The UR3e launch file doesn't record a bag; record at least
  /joint_states  /force_torque_sensor_broadcaster/wrench
  /virtual_spring/joint_torques  /virtual_spring_node/spring_states  /rosout
Check the wrench's frame_id once (--wrench-frame tool|base, default tool)
and its sign with a known pull (--wrench-sign).

Spring balance (any robot): an analog balance in the pull cord, read by
springcontroller's spring_balance_reader (calibrated in N) and recorded as
  /spring_balance/wrench
gives the breakaway and pull forces, so force_n can stay blank. It's too
slow for the ft_* force regression. With the UR3e's wrist sensor in the same
bag, the balance's readings go in bal_Fs / bal_F and summary checks them
against the sensor: do that once before relying on it on the Gen2/Gen3.

Usage (springcontroller venv python, workspace sourced):
  python3 analysis/impedance_id/impedance_id.py overview ~/bags/ur3e_p1 --robot ur3e
  python3 analysis/impedance_id/impedance_id.py fit segments.csv --out impedance_results
  python3 analysis/impedance_id/impedance_id.py summary impedance_results/results.csv
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import sys
import textwrap
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import idbag  # noqa: E402
import idfit  # noqa: E402

TESTS = ("drift", "breakaway", "pull", "oscillation", "stability")
# Breakaway peak search around the onset for the camera spring balance: its
# 5-frame median shows the peak ~2 frames late (~0.07 s at 30 Hz, ~0.13 s at
# 15 Hz). post_s grows to 3 frames for slower cameras (balance_window()).
BALANCE_WINDOW = {"pre_s": 0.3, "post_s": 0.2}


def balance_window(bal_dt: float) -> dict:
    post = BALANCE_WINDOW["post_s"]
    if np.isfinite(bal_dt):
        post = max(post, 3 * bal_dt)
    return {"pre_s": BALANCE_WINDOW["pre_s"], "post_s": post}
SEGMENT_COLUMNS = ["bag", "robot", "pose", "test", "start", "end", "axis",
                   "force_n", "k_test", "d_test", "notes"]


# ── Small helpers ─────────────────────────────────────────────────────────────

def _float(s, default=np.nan) -> float:
    if s is None:
        return default
    try:
        return float(s) if str(s).strip() != "" else default
    except (TypeError, ValueError):
        return default


def _fmt(v):
    if isinstance(v, (bool, np.bool_)):
        return str(bool(v))
    if isinstance(v, (float, np.floating)):
        return "" if not np.isfinite(v) else f"{float(v):.6g}"
    return v


def _write_csv(path: Path, rows: list[dict], first_cols: list[str] | None = None):
    cols = list(first_cols or [])
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: _fmt(r.get(k, "")) for k in cols})


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def resolve_bag(bag: str, csv_dir: Path) -> str:
    p = Path(os.path.expanduser(bag))
    return str(p if p.is_absolute() else (csv_dir / p).resolve())


# ── overview ──────────────────────────────────────────────────────────────────

def motion_windows(t, speed, threshold, merge_gap_s=1.0, min_len_s=0.2):
    """[(t_start, t_end)] spans where tip speed > threshold, merging gaps
    shorter than merge_gap_s and dropping blips shorter than min_len_s."""
    on = np.asarray(speed) > threshold
    spans, start = [], None
    for i, m in enumerate(on):
        if m and start is None:
            start = t[i]
        elif not m and start is not None:
            spans.append([start, t[i - 1]])
            start = None
    if start is not None:
        spans.append([start, t[-1]])
    merged = []
    for s in spans:
        if merged and s[0] - merged[-1][1] < merge_gap_s:
            merged[-1][1] = s[1]
        else:
            merged.append(s)
    return [(a, b) for a, b in merged if b - a >= min_len_s]


_LABEL_FIELDS = (
    # (CSV column, pattern): a number with its unit/prefix, e.g. "5N", "4.5 N",
    # "K80", "K 80", "D2". Units are case-sensitive so "n" in a word can't match.
    ("force_n", re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)\s?N\b")),
    ("k_test", re.compile(r"\bK\s?(\d+(?:\.\d+)?)\b")),
    ("d_test", re.compile(r"\bD\s?(\d+(?:\.\d+)?)\b")),
)


_AXIS_WORD = re.compile(r"(?:^|\s)([+-]?)([xyz])(?=$|[\s,:;)])")
_AXIS_SPELLED = re.compile(r"\b(positive|negative|pos|neg)\s+([xyz])\b", re.I)


def clean_label(text: str) -> str:
    """Label text without a leading "label" (sending "label drift" through
    the label shell function, or `ros2 topic pub` by hand, records that word too)."""
    return re.sub(r"^\s*label\b[\s:]*", "", text, flags=re.I).strip()


def is_end_marker(text: str) -> bool:
    """Labels that only mark the end of a test ("breakaway 2-done") or are
    empty: ignored, so they don't land on the next test's burst."""
    t = clean_label(text)
    return not t or re.search(r"\bdone\b", t, re.I) is not None


def parse_label(text: str) -> dict:
    """
    A test label typed during the session, e.g. "pull 5N +x" or
    "stability K80 D2": the first word is the test (if it's one of TESTS),
    plus force_n / k_test / d_test when the text gives them, and axis_dir
    ("+x", "-y", "negative y", ...) when it names a direction. The whole
    label also goes in notes.
    """
    text = clean_label(text)
    words = text.split()
    out = {"notes": text}
    if words and words[0].lower().rstrip(":,") in TESTS:
        out["test"] = words[0].lower().rstrip(":,")
    for col, pat in _LABEL_FIELDS:
        m = pat.search(text)
        if m:
            out[col] = m.group(1)
    m = _AXIS_SPELLED.search(text)
    if m:
        out["axis_dir"] = ("-" if m.group(1).lower().startswith("neg") else "") + m.group(2)
    else:
        m = _AXIS_WORD.search(text)
        if m:
            out["axis_dir"] = ("-" if m.group(1) == "-" else "") + m.group(2)
    return out


def label_bursts(wins, labels_t, labels, max_wait_s: float = 15.0) -> list:
    """For each motion burst (t_start, t_end), the index of its label in
    `labels`, or None. A label goes to the burst in progress or next to
    start when it was published (the first burst ending after it), so one
    sent during the hold before letting go still counts even if that hold
    merged into the move back to the pose; the latest wins if several land
    on one burst. End markers and empty labels are skipped. Bursts that
    ended before any new label (moves back to the pose, bumps) get none.
    A burst starting more than max_wait_s after the label isn't its test:
    that test didn't move (see unmatched_label_rows)."""
    out = [None] * len(wins)
    order = sorted(range(len(labels)), key=lambda k: labels_t[k])
    for k in order:
        if is_end_marker(labels[k]):
            continue
        for i, (w0, w1) in enumerate(wins):
            if w1 >= labels_t[k]:
                if w0 - labels_t[k] <= max_wait_s:
                    out[i] = k
                break
    return out


def unmatched_label_rows(labels_t, labels, used, t_end, max_len_s=20.0):
    """
    (start, end, label index) for labeled tests that produced no motion
    burst, e.g. a breakaway that never broke free: from just before the
    label to the next label (end markers included), at most max_len_s.
    """
    rows = []
    times = sorted(labels_t)
    for k, (t, lab) in enumerate(zip(labels_t, labels)):
        if k in used or is_end_marker(lab) or "test" not in parse_label(lab):
            continue
        later = [tt for tt in times if tt > t]
        end = min(later[0] if later else t_end, t + max_len_s, t_end)
        rows.append((max(0.0, t - 0.5), end, k))
    return rows


def cmd_overview(a):
    data = idbag.read_bag(a.bag, a.robot, a.joint_states, a.wrench_topic)
    fk = idbag.make_fk(a.robot, a.urdf)
    tu, qu, dt = idfit.resample_uniform(data["t"], data["q"])
    P, _ = fk(qu)
    P = P - P[0]
    v = np.column_stack([idfit.sg_derivs(P[:, k], dt, a.sg_window_ms / 1000)[1]
                         for k in range(3)])
    speed = np.linalg.norm(v, axis=1)
    wins = motion_windows(tu, speed, a.threshold)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    name = Path(a.bag).name
    rows = []
    has_labels = "labels" in data
    burst_labels = (label_bursts(wins, data["labels_t"], data["labels"]) if has_labels
                    else [None] * len(wins))

    def new_row(t0, t1):
        return {"bag": str(Path(a.bag).resolve()), "robot": a.robot, "pose": "",
                "test": "", "start": round(t0, 2), "end": round(t1, 2), "axis": "auto",
                "force_n": "", "k_test": "", "d_test": "", "notes": ""}

    for (w0, w1), k in zip(wins, burst_labels):
        row = new_row(max(0.0, w0 - 1.0), min(tu[-1], w1 + 1.5))
        if k is not None:
            info = parse_label(data["labels"][k])
            info.pop("axis_dir", None)   # the motion gives the axis
            row.update(info)
        rows.append(row)
    n_still = 0
    if has_labels:
        used = {k for k in burst_labels if k is not None}
        for t0, t1, k in unmatched_label_rows(data["labels_t"], data["labels"], used, tu[-1]):
            # No motion to take an axis from: use the label's direction, if any.
            row = new_row(t0, t1)
            info = parse_label(data["labels"][k])
            row["axis"] = info.pop("axis_dir", "auto").lstrip("-")
            info["notes"] += " [no motion]"
            row.update(info)
            rows.append(row)
            n_still += 1
        rows.sort(key=lambda r: r["start"])
    seg_path = out / f"{name}_segments.csv"
    _write_csv(seg_path, rows, SEGMENT_COLUMNS)

    plt = _plt()
    has_bal = "balance_f" in data
    fig, ax = plt.subplots(4 + ("wrench_f" in data) + has_bal, 1, sharex=True,
                           figsize=(14, 10), constrained_layout=True)
    for k, lab in enumerate("xyz"):
        ax[k].plot(tu, 100 * P[:, k], lw=0.8)
        ax[k].set_ylabel(f"tip {lab} (cm)")
    ax[3].plot(tu, 100 * speed, lw=0.8, color="k")
    ax[3].axhline(100 * a.threshold, color="gray", ls=":", lw=0.8)
    ax[3].set_ylabel("speed (cm/s)")
    if "wrench_f" in data:
        for k, lab in enumerate("xyz"):
            ax[4].plot(data["wrench_t"], data["wrench_f"][:, k], lw=0.6, label=f"F{lab}")
        ax[4].set_ylabel(f"wrench ({data.get('wrench_frame') or '?'}) N")
        ax[4].legend(loc="upper right", fontsize=7)
    if has_bal:
        ax[-1].plot(data["balance_t"], data["balance_f"], lw=0.8, color="C3")
        ax[-1].set_ylabel("spring balance (N)")
    for i, r in enumerate(rows):
        for axx in ax:
            axx.axvspan(r["start"], r["end"], color="C1", alpha=0.12)
        ax[0].text(r["start"], ax[0].get_ylim()[1], f" {i + 1}", va="top", fontsize=8)
    if has_labels:
        for tl, lab in zip(data["labels_t"], data["labels"]):
            for axx in ax:
                axx.axvline(tl, color="C2", lw=0.8, ls="--")
            ax[3].text(tl, ax[3].get_ylim()[1], f" {clean_label(lab)}", va="top", fontsize=7,
                       color="0.5" if is_end_marker(lab) else "C2", rotation=90)
    ax[-1].set_xlabel("seconds since first joint state")
    for axx in ax:
        axx.grid(alpha=0.3)
        axx.minorticks_on()
    fig.suptitle(f"{name} ({a.robot}) -- {len(rows)} motion bursts; numbers = rows in "
                 f"{seg_path.name}")
    png = out / f"{name}_overview.png"
    fig.savefig(png, dpi=110)
    plt.close(fig)

    print(f"joint states: {data['joint_states_topic']}, {len(data['t'])} msgs, "
          f"{1 / dt:.0f} Hz, {tu[-1]:.1f} s")
    print(f"wrench: {'yes, frame ' + repr(data.get('wrench_frame')) if 'wrench_f' in data else 'no'}"
          f";  spring torques: {'yes' if 'tau' in data else 'no'}"
          f";  spring states: {'yes (k_test/d_test read from the bag)' if 'springs' in data else 'no (type k_test/d_test)'}"
          f";  spring balance: {'yes (breakaway/pull force read from the bag)' if has_bal else 'no'}")
    print(f"{len(rows)} motion bursts -> {seg_path}")
    if has_labels:
        n_lab = sum(1 for r in rows if r["test"]) - n_still
        print(f"labels: {len(data['labels'])} in the bag; {n_lab} bursts got a test from one; "
              f"{n_still} labeled tests had no motion (rows marked [no motion]). "
              "Unlabeled bursts (blank test) are usually moves back to the pose: delete them.")
    print(f"plot -> {png}")
    gauge = "" if has_bal or "wrench_f" in data else " (and force_n for gauge tests)"
    print(f"Next: fill in `test` for each row{gauge}, check start/end "
          "against the plot, delete rows that aren't tests, then run `fit`. "
          "See README step 3.")


# ── fit ───────────────────────────────────────────────────────────────────────

class BagCache:
    def __init__(self, a):
        self.a = a
        self.data = {}
        self.fk = {}

    def get(self, bag, robot):
        key = (bag, robot)
        if key not in self.data:
            self.data[key] = idbag.read_bag(bag, robot, self.a.joint_states, self.a.wrench_topic)
        if robot not in self.fk:
            self.fk[robot] = idbag.make_fk(robot, self.a.urdf)
        return self.data[key], self.fk[robot]


def segment_signals(data, fk, t0, t1, axis, a):
    """Uniformly resampled tip signals for one segment, projected on its axis."""
    sel = (data["t"] >= t0) & (data["t"] <= t1)
    if sel.sum() < 10:
        raise ValueError(f"only {int(sel.sum())} joint-state samples in [{t0}, {t1}]")
    tu, qu, dt = idfit.resample_uniform(data["t"][sel], data["q"][sel])
    P, Rm = fk(qu)
    u = idfit.motion_axis(P, axis)
    x_raw = idfit.project(P, u)
    x, v, acc = idfit.sg_derivs(x_raw, dt, a.sg_window_ms / 1000)
    s = {"t": tu, "dt": dt, "P": P, "u": u, "x": x, "x_raw": x_raw, "v": v, "a": acc,
         "f": None, "f_source": "", "f_bal": None, "f_mag": None, "bal_dt": np.nan,
         "tau": None}

    if "wrench_f" in data:
        wt, wf = data["wrench_t"], data["wrench_f"]
        wsel = (wt >= t0 - 0.1) & (wt <= t1 + 0.1)
        if wsel.sum() >= 4:
            fu = np.column_stack([np.interp(tu, wt[wsel], wf[wsel, k]) for k in range(3)])
            fb = idbag.wrench_to_base(fu, Rm, a.wrench_frame) * a.wrench_sign
            f_axis = fb @ u
            tare = tu >= tu[-1] - a.tare_s
            f_axis = f_axis - np.median(f_axis[tare])
            # whole force, any direction (a test that never moved has no axis)
            s["f_mag"] = np.linalg.norm(fb - np.median(fb[tare], axis=0), axis=1)
            # smooth with the same SG window so force and acceleration line up
            s["f"] = idfit.sg_derivs(f_axis, dt, a.sg_window_ms / 1000)[0]
            s["f_source"] = "wrench"
    if "balance_f" in data:
        bt, bf = data["balance_t"], data["balance_f"]
        bsel = (bt >= t0 - 0.5) & (bt <= t1 + 0.5)
        if bsel.sum() >= 4:
            # Cord tension: a magnitude (a slack cord reads 0, so no tare),
            # pulling the tip the way it goes. Signed by the direction of the
            # segment's largest excursion along the axis.
            tension = np.clip(np.interp(tu, bt[bsel], bf[bsel]), 0.0, None)
            s["bal_dt"] = float(np.median(np.diff(bt[bsel])))
            peak = x[np.argmax(np.abs(x - x[0]))] - x[0]
            s["f_bal"] = (1.0 if peak >= 0 else -1.0) * tension
            if s["f"] is None:
                s["f"], s["f_source"] = s["f_bal"], "balance"
    if "tau" in data:
        tt, tau = data["tau_t"], data["tau"]
        tsel = (tt >= t0 - 0.1) & (tt <= t1 + 0.1)
        if tsel.sum() >= 4:
            s["tau"] = np.column_stack([np.interp(tu, tt[tsel], tau[tsel, k])
                                        for k in range(tau.shape[1])])
    return s


def fit_segment(row, s, a):
    test = row["test"]
    k = _float(row.get("k_test"), 0.0)
    d = _float(row.get("d_test"), 0.0)
    out = {"axis_vec": ",".join(f"{c:.3f}" for c in s["u"]),
           "axis_label": idfit.axis_label(s["u"]),
           "off_axis": idfit.off_axis_fraction(s["P"], s["u"]),
           "dt": s["dt"], "excursion_cm": 100 * float(np.ptp(s["x"])),
           "has_wrench": s["f_source"] == "wrench", "force_source": s["f_source"]}
    curve = None
    if test == "drift":
        out.update(idfit.fit_drift(s["t"], s["x"], s["v"], a.threshold))
    elif test == "breakaway":
        out.update(idfit.fit_breakaway(s["t"], s["v"], s["f"], a.threshold,
                                       **(balance_window(s["bal_dt"])
                                          if s["f_source"] == "balance" else {})))
        if not out["moved"]:
            # Never broke free: Fs is above the largest force applied.
            mag = s["f_bal"] if s["f_bal"] is not None else s["f_mag"]
            if mag is not None:
                out["F_max_no_break"] = float(np.max(np.abs(mag)))
                out["warning"] = (f"didn't break away: Fs > {out['F_max_no_break']:.2f} N "
                                  "(largest force applied)")
    elif test == "pull":
        out.update(idfit.fit_pull(s["t"], s["v"], s["f"], a.threshold))
    elif test == "oscillation":
        r = idfit.fit_oscillation(s["t"], s["x"])
        curve = (r.pop("t_fit"), r.pop("x_fit"))
        out.update(r)
        if k > 0:
            out.update(idfit.oscillation_to_mass_damping(r["wn"], r["zeta"], k, d))
        else:
            out["warning"] = ("no test-spring stiffness (k_test blank and no single "
                              "position spring in the bag's spring_states): no M or b")
    elif test == "stability":
        r = idfit.stability_metrics(s["t"], s["x"], s["v"], tau=s["tau"],
                                    hf_hz=a.hf_hz)
        out.update(r)
        o = idfit.fit_oscillation(s["t"], s["x"])
        curve = (o["t_fit"], o["x_fit"])
        out.update(osc_wn=o["wn"], osc_zeta=o["zeta"], osc_r2=o["r2"])
    else:
        raise ValueError(f"unknown test {test!r} (one of {', '.join(TESTS)})")

    # Wrist sensor and balance both recorded (UR3e): the balance's own
    # reading, to check it against the sensor (summary's balance check).
    if s["f_source"] == "wrench" and s["f_bal"] is not None:
        if test == "breakaway":
            out["bal_Fs"] = idfit.fit_breakaway(s["t"], s["v"], s["f_bal"], a.threshold,
                                                **balance_window(s["bal_dt"]))["Fs_measured"]
        elif test == "pull":
            out["bal_F"] = idfit.fit_pull(s["t"], s["v"], s["f_bal"], a.threshold)["F_measured"]

    # The full force regression (ft_*) needs the wrist sensor: the camera
    # balance (~30 Hz, median-filtered, lagging) is too slow for M and b.
    if s["f_source"] == "wrench":
        # Smoothing smears the release (a step in acceleration) over one SG
        # window; leave that stretch out of the force regression.
        mask = None
        rel = _float(out.get("release_s"))
        if np.isfinite(rel):
            mask = s["t"] >= rel + a.sg_window_ms / 1000
        ft = idfit.regress_dynamics(s["f"], s["v"], s["a"], x=s["x"], k_test=k, d_test=d,
                                    mask=mask)
        out.update({f"ft_{kk}": vv for kk, vv in ft.items()})
    # Off-axis only means something once the tip actually moved (> ~3 mm):
    # sub-mm jitter of an arm that stayed put has no direction.
    if out["off_axis"] > 0.3 and out["excursion_cm"] > 0.3:
        out["warning"] = (out.get("warning", "") + "; " if out.get("warning") else "") + \
            f"motion {out['off_axis']:.0%} off-axis"
    return out, curve


def plot_segment(path: Path, row, s, res, curve):
    plt = _plt()
    n = 3 if s["f"] is not None else 2
    fig, ax = plt.subplots(n, 1, sharex=True, figsize=(9, 2.4 * n), constrained_layout=True)
    ax[0].plot(s["t"], 100 * s["x_raw"], ".", ms=2, color="0.6", label="tip (raw)")
    ax[0].plot(s["t"], 100 * s["x"], lw=1, label="smoothed")
    if curve is not None and np.isfinite(curve[1]).any():
        ax[0].plot(curve[0], 100 * curve[1], "r--", lw=1, label="fit")
    for key in ("onset_s", "release_s"):
        if np.isfinite(_float(res.get(key))):
            for axx in ax:
                axx.axvline(res[key], color="g", ls=":", lw=1)
    ax[0].set_ylabel(f"along {res['axis_label']} (cm)")
    ax[0].legend(fontsize=7, loc="best")
    ax[1].plot(s["t"], 100 * s["v"], lw=1)
    ax[1].set_ylabel("velocity (cm/s)")
    if s["f"] is not None:
        ax[2].plot(s["t"], s["f"], lw=1, label=s["f_source"])
        if s["f_source"] == "wrench" and s["f_bal"] is not None:
            ax[2].plot(s["t"], s["f_bal"], lw=1, label="balance")
        ax[2].set_ylabel("F_ext along axis (N)")
        ax[2].legend(fontsize=7, loc="best")
    ax[-1].set_xlabel("s")
    for axx in ax:
        axx.grid(alpha=0.3)
    keys = {"drift": ["a0", "v_terminal", "terminal_reached"],
            "breakaway": ["onset_s", "Fs_measured"],
            "pull": ["v_steady", "steady_s", "F_measured"],
            "oscillation": ["M", "b_robot", "zeta", "wn", "r2", "model", "decay"],
            "stability": ["stable", "decay_ratio", "f_dominant", "hf_fraction",
                          "tau_hf_fraction"]}[row["test"]]
    if s["f_source"] == "wrench":
        keys = keys + ["ft_M", "ft_b", "ft_Fc", "ft_r2", "bal_Fs", "bal_F"]
    txt = textwrap.fill("  ".join(f"{kk}={_fmt(res.get(kk))}" for kk in keys), 110)
    if res.get("warning"):
        txt += f"\n[!] {res['warning']}"
    fig.suptitle(f"{row.get('_n')}: {row['robot']} {row.get('pose', '')} {row['test']} "
                 f"[{row['start']}-{row['end']}s]\n{txt}", fontsize=8)
    fig.savefig(path, dpi=100)
    plt.close(fig)


def _keep_row(r: dict) -> bool:
    if not r["test"]:
        print(f"row {r['_n']}: no test, skipped")
        return False
    if r["test"] not in TESTS:
        print(f"row {r['_n']}: test {r['test']!r} not one of {', '.join(TESTS)}, skipped")
        return False
    if r["robot"] not in idbag.ROBOTS:
        print(f"row {r['_n']}: robot {r['robot']!r} not one of {list(idbag.ROBOTS)}, skipped")
        return False
    return True


def load_segments(path: Path) -> list[dict]:
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    for i, r in enumerate(rows, start=1):
        r["_n"] = i
        r["test"] = (r.get("test") or "").strip().lower()
        r["robot"] = (r.get("robot") or "").strip().lower()
        r["axis"] = (r.get("axis") or "auto").strip() or "auto"
    return rows


def _wrap(d):
    return (np.asarray(d, dtype=float) + np.pi) % (2 * np.pi) - np.pi


def assign_poses(rows: list[dict], tol_rad: float = 0.15):
    """
    Fill blank `pose` from each row's starting joint angles (row["_q0"]):
    rows of the same robot whose joints are all within tol_rad of a pose's
    first segment share its name, P1, P2, ... in order of first
    appearance. Angle differences wrap at +-pi (continuous joints).
    Typed-in pose names are kept and never reused for an automatic pose.
    Sets row["pose_source"] to "csv" or "auto".
    """
    used = {(r["robot"], (r.get("pose") or "").strip()) for r in rows
            if (r.get("pose") or "").strip()}
    refs: dict[str, list] = {}
    for r in rows:
        if (r.get("pose") or "").strip():
            r["pose_source"] = "csv"
            continue
        q = r.get("_q0")
        if q is None:
            continue
        robot = r["robot"]
        for name, q_ref in refs.setdefault(robot, []):
            if np.all(np.abs(_wrap(q - q_ref)) <= tol_rad):
                r["pose"] = name
                break
        else:
            k = len(refs[robot]) + 1
            while (robot, f"P{k}") in used:
                k += 1
            name = f"P{k}"
            used.add((robot, name))
            refs[robot].append((name, q))
            r["pose"] = name
        r["pose_source"] = "auto"


def apply_spring_states(row: dict, data: dict):
    """
    Fill blank k_test/d_test from the bag's spring_states, at the middle of
    the segment, and flag springs left on during a test meant to have none.
    Sets k_source ("csv" / "bag" / ""), springs_active, spring_note.
    """
    t_mid = 0.5 * (_float(row["start"]) + _float(row["end"]))
    snap = idbag.springs_at(data, t_mid)
    info = idbag.test_spring_from_states(snap)
    row["springs_active"] = " ".join(info["active"])
    notes = []
    if row["test"] in ("oscillation", "stability"):
        if np.isfinite(_float(row.get("k_test"))):
            row["k_source"] = "csv"
        elif np.isfinite(info["k"]):
            row["k_test"] = info["k"]
            row["k_source"] = "bag"
            if not np.isfinite(_float(row.get("d_test"))):
                row["d_test"] = info["d"]
        else:
            row["k_source"] = ""
        if info["note"]:
            notes.append(info["note"])
    elif info["active"]:
        notes.append(f"{row['test']} test with springs on: {', '.join(info['active'])}")
    row["spring_note"] = "; ".join(notes)


def cmd_fit(a):
    seg_path = Path(a.segments)
    rows = [r for r in load_segments(seg_path) if _keep_row(r)]
    out = Path(a.out)
    (out / "plots").mkdir(parents=True, exist_ok=True)
    cache = BagCache(a)

    # Pass 1: load bags, starting joint angles (for poses), spring settings.
    for row in rows:
        try:
            row["_bag"] = resolve_bag(row["bag"], seg_path.parent)
            data, _ = cache.get(row["_bag"], row["robot"])
            t0 = _float(row["start"])
            sel = (data["t"] >= t0) & (data["t"] <= t0 + 0.2)
            if sel.any():
                row["_q0"] = np.median(data["q"][sel], axis=0)
            apply_spring_states(row, data)
        except Exception as exc:
            row["_error"] = str(exc)
    assign_poses(rows, a.pose_tol_rad)

    # Pass 2: fit.
    results = []
    for row in rows:
        n = row["_n"]
        base = {k: v for k, v in row.items() if not k.startswith("_")}
        base["row"] = n
        if row.get("_q0") is not None:
            base["pose_q"] = " ".join(f"{v:.2f}" for v in row["_q0"])
        if row.get("_error"):
            base["error"] = row["_error"]
            print(f"row {n}: ERROR {row['_error']}")
            results.append(base)
            continue
        try:
            data, fk = cache.get(row["_bag"], row["robot"])
            s = segment_signals(data, fk, _float(row["start"]), _float(row["end"]),
                                row["axis"], a)
            res, curve = fit_segment(row, s, a)
            if row.get("spring_note"):
                res["warning"] = "; ".join(w for w in (res.get("warning"), row["spring_note"]) if w)
            png = out / "plots" / f"{n:03d}_{row['robot']}_{row.get('pose', '')}_{row['test']}.png"
            plot_segment(png, row, s, res, curve)
            base.update(res)
            base["plot"] = str(png.relative_to(out))
            print(f"row {n}: {row['robot']} {row.get('pose', '')} {row['test']} "
                  f"{res['axis_label']}: " + _one_line(row["test"], res))
        except Exception as exc:  # keep going; one bad row shouldn't lose the rest
            base["error"] = str(exc)
            print(f"row {n}: ERROR {exc}")
        results.append(base)
    res_path = out / "results.csv"
    _write_csv(res_path, results, ["row"] + SEGMENT_COLUMNS)
    print(f"\n{len(results)} rows -> {res_path}\ncheck plots -> {out / 'plots'}")
    print(f"Next: python3 {Path(__file__).name} summary {res_path}")


def _one_line(test, r):
    pick = {"drift": ["a0", "v_terminal"], "breakaway": ["Fs_measured"],
            "pull": ["v_steady", "F_measured"],
            "oscillation": ["M", "b_robot", "zeta", "r2"],
            "stability": ["stable", "decay_ratio", "f_dominant"]}[test]
    if r.get("has_wrench"):
        pick += ["ft_M", "ft_b"]
    if r.get("force_source") == "balance" and test in ("breakaway", "pull"):
        pick += ["force_source"]
    s = ", ".join(f"{k}={_fmt(r.get(k))}" for k in pick)
    return s + (f"  [!] {r['warning']}" if r.get("warning") else "")


# ── summary ───────────────────────────────────────────────────────────────────

def _med(vals):
    v = np.array([x for x in vals if np.isfinite(x)], dtype=float)
    return float(np.median(v)) if len(v) else np.nan


def _ratio_ok(a_, b_, tol):
    if not (np.isfinite(a_) and np.isfinite(b_) and b_ != 0):
        return ""
    return "yes" if abs(a_ / b_ - 1) <= tol else "NO"


def assign_axis_groups(rows: list[dict], cluster_deg: float = 20.0):
    """
    Name each row's test axis for grouping (sets r["_axis"]):
      * within 10 deg of a base axis -> "x" / "y" / "z" (sign dropped:
        pushing and pulling along x both measure x)
      * otherwise rows of the same robot + pose whose directions are within
        cluster_deg of each other (either sign) share a name: "dir1", ...
        "auto" axes come out a little different every segment, and a tip
        moving on an arc turns its direction as it goes.
    """
    clusters: dict[tuple, list] = {}
    for r in rows:
        lab = (r.get("axis_label") or "").lstrip("-")
        if lab in ("x", "y", "z") or not r.get("axis_vec"):
            r["_axis"] = lab or (r.get("axis") or "").lstrip("-")
            continue
        u = np.array([float(c) for c in r["axis_vec"].split(",")])
        key = (r.get("robot"), r.get("pose", ""))
        for name, ref in clusters.setdefault(key, []):
            if abs(u @ ref) >= np.cos(np.radians(cluster_deg)):
                r["_axis"] = name
                break
        else:
            name = f"dir{len(clusters[key]) + 1}"
            clusters[key].append((name, u))
            r["_axis"] = name


def summarize(rows: list[dict], tol: float = 0.2, T_override: float | None = None):
    assign_axis_groups(rows)
    good = [r for r in rows if not r.get("error")]

    # Step 1: robot x pose x axis
    step1 = []
    keys = sorted({(r["robot"], r.get("pose", ""), r["_axis"]) for r in good
                   if r["test"] != "stability"})
    for robot, pose, ax in keys:
        g = [r for r in good if (r["robot"], r.get("pose", ""), r["_axis"]) == (robot, pose, ax)]
        by = {t: [r for r in g if r["test"] == t] for t in TESTS}
        osc = by["oscillation"]
        M_osc = _med([_float(r.get("M")) for r in osc])
        b_osc = _med([_float(r.get("b_robot")) for r in osc])
        pulls = by["pull"]
        F_pull = [(_float(r.get("force_n")) if np.isfinite(_float(r.get("force_n")))
                   else _float(r.get("F_measured"))) for r in pulls]
        line = idfit.fit_force_speed_line(F_pull, [_float(r.get("v_steady")) for r in pulls])
        Fs = _med([(_float(r.get("force_n")) if np.isfinite(_float(r.get("force_n")))
                    else _float(r.get("Fs_measured"))) for r in by["breakaway"]
                   if str(r.get("moved")) != "False"])
        # Breakaways that never broke free: Fs is at least the largest force tried.
        no_break = [_float(r.get("F_max_no_break")) for r in by["breakaway"]
                    if str(r.get("moved")) == "False"]
        Fs_above = max([f for f in no_break if np.isfinite(f)], default=np.nan)
        a0 = _med([_float(r.get("a0")) for r in by["drift"]])
        v_term = _med([_float(r.get("v_terminal")) for r in by["drift"]
                       if str(r.get("terminal_reached")) == "True"])
        # F/T fit: only segments where a person or spring actually drove the motion
        ft_rows = [r for r in g if r["test"] in ("pull", "oscillation")
                   and np.isfinite(_float(r.get("ft_M")))]
        ft_M = _med([_float(r.get("ft_M")) for r in ft_rows])
        ft_b = _med([_float(r.get("ft_b")) for r in ft_rows])
        ft_Fc = _med([_float(r.get("ft_Fc")) for r in ft_rows])
        # F_bias only from tests without a test spring: with one, the
        # spring's anchor position lands in the same constant term.
        ft_Fb = _med([_float(r.get("ft_F_bias")) for r in g
                      if r["test"] in ("drift", "pull", "breakaway")
                      and np.isfinite(_float(r.get("ft_F_bias")))])
        # Spring balance vs. wrist sensor, where both were recorded (UR3e):
        # |balance| / |sensor| for each breakaway peak and steady pull.
        bal_ratios = [abs(_float(r.get(kb))) / abs(_float(r.get(ks)))
                      for r in g for kb, ks in (("bal_F", "F_measured"), ("bal_Fs", "Fs_measured"))
                      if np.isfinite(_float(r.get(kb))) and _float(r.get(ks), 0.0) != 0
                      and np.isfinite(_float(r.get(ks)))]
        bal_ratio = _med(bal_ratios)
        M_best = M_osc if np.isfinite(M_osc) else ft_M
        b_best = b_osc if np.isfinite(b_osc) else (line["b"] if np.isfinite(line["b"]) else ft_b)
        Fc_best = line["Fc"] if np.isfinite(line["Fc"]) else ft_Fc
        Fc_or0 = abs(Fc_best) if np.isfinite(Fc_best) else 0.0
        # Drifting from rest, the bias force is opposed by sliding friction
        # from the start: M*a0 = F_bias - Fc (in the drift direction), and at
        # terminal speed b*v = F_bias - Fc. So Fc is added back, signed along
        # the drift. Without a friction estimate this reads low by Fc.
        if np.isfinite(M_best) and np.isfinite(a0):
            F_bias = M_best * a0 + np.sign(a0) * Fc_or0
        else:
            F_bias = ft_Fb
        F_bias_check = (np.sign(v_term) * (b_best * abs(v_term) + Fc_or0)
                        if np.isfinite(b_best) and np.isfinite(v_term) else np.nan)
        step1.append({
            "robot": robot, "pose": pose, "axis": ax,
            "M_kg": M_best, "b_Ns_per_m": b_best,
            "Fc_N": Fc_best,
            "Fs_N": Fs,
            "Fs_above_N": Fs_above,
            "F_bias_N": F_bias,
            "M_osc": M_osc, "b_osc": b_osc, "n_osc": len(osc),
            "b_pull": line["b"], "Fc_pull": line["Fc"], "pull_r2": line["r2"], "n_pull": line["n"],
            "a0_drift": a0, "v_terminal": v_term, "n_drift": len(by["drift"]),
            "F_bias_check_b_v": F_bias_check,
            "ft_M": ft_M, "ft_b": ft_b, "ft_Fc": ft_Fc, "ft_F_bias": ft_Fb, "n_ft": len(ft_rows),
            "osc_vs_ft_M_ok": _ratio_ok(M_osc, ft_M, tol),
            "osc_vs_ft_b_ok": _ratio_ok(b_osc, ft_b, tol),
            "balance_vs_ft": bal_ratio, "n_balance": len(bal_ratios),
            "balance_vs_ft_ok": _ratio_ok(bal_ratio, 1.0, tol),
        })

    # Step 2: robot x axis x D
    step2 = []
    stab = [r for r in good if r["test"] == "stability"]
    for robot, ax, d in sorted({(r["robot"], r["_axis"], _float(r.get("d_test"), 0.0)) for r in stab}):
        g = sorted([r for r in stab if (r["robot"], r["_axis"], _float(r.get("d_test"), 0.0))
                    == (robot, ax, d)], key=lambda r: _float(r.get("k_test")))
        ks = [_float(r.get("k_test")) for r in g]
        st = [str(r.get("stable")) == "True" for r in g]
        unstable = [k for k, s in zip(ks, st) if not s]
        k_unst = min(unstable) if unstable else np.nan
        stable_below = [k for k, s in zip(ks, st) if s and (not unstable or k < k_unst)]
        k_stab = max(stable_below) if stable_below else np.nan
        T = T_override or _med([_float(r.get("dt")) for r in g])
        b_rob = _med([s1["b_Ns_per_m"] for s1 in step1
                      if s1["robot"] == robot and s1["axis"] == ax])
        step2.append({
            "robot": robot, "axis": ax, "D": d,
            "K_stable_max": k_stab, "K_first_unstable": k_unst,
            "K_working_max": 0.5 * k_stab if np.isfinite(k_stab) else np.nan,
            "K_passivity_pred": idfit.passivity_k_max(b_rob, d, T),
            "b_robot_used": b_rob, "T_s": T,
            "points": " ".join(f"{k:g}{'' if s else '*'}" for k, s in zip(ks, st)),
        })
    return step1, step2


def _print_table(rows, cols, title):
    print(f"\n{title}")
    if not rows:
        print("  (none)")
        return
    w = {c: max(len(c), *(len(str(_fmt(r.get(c, "")))) for r in rows)) for c in cols}
    print("  " + "  ".join(c.ljust(w[c]) for c in cols))
    for r in rows:
        print("  " + "  ".join(str(_fmt(r.get(c, ""))).ljust(w[c]) for c in cols))


def cmd_summary(a):
    with open(a.results, newline="") as fh:
        rows = list(csv.DictReader(fh))
    step1, step2 = summarize(rows, a.tol, a.T)
    out = Path(a.out) if a.out else Path(a.results).parent
    _write_csv(out / "step1_summary.csv", step1)
    _write_csv(out / "step2_summary.csv", step2)
    _print_table(step1, ["robot", "pose", "axis", "M_kg", "b_Ns_per_m", "Fc_N", "Fs_N",
                         "Fs_above_N", "F_bias_N", "n_osc", "n_pull", "n_drift"],
                 "STEP 1 -- the robot's own impedance at the tip")
    ft = [r for r in step1 if r["n_ft"]]
    if ft:
        _print_table(ft, ["robot", "pose", "axis", "M_osc", "ft_M", "osc_vs_ft_M_ok",
                          "b_osc", "ft_b", "osc_vs_ft_b_ok"],
                     f"Cross-check: oscillation (no sensor) vs wrist F/T, within {a.tol:.0%}?")
    bal = [r for r in step1 if r["n_balance"]]
    if bal:
        _print_table(bal, ["robot", "pose", "axis", "balance_vs_ft", "n_balance",
                           "balance_vs_ft_ok"],
                     f"Cross-check: spring balance / wrist F/T (breakaway + pull), "
                     f"within {a.tol:.0%} of 1?")
    _print_table(step2, ["robot", "axis", "D", "K_stable_max", "K_first_unstable",
                         "K_working_max", "K_passivity_pred", "points"],
                 "STEP 2 -- stable K per D  (points: k tested, * = unstable)")
    errs = [r for r in rows if r.get("error")]
    if errs:
        print(f"\n{len(errs)} rows had errors and were left out: rows "
              + ", ".join(str(r.get("row")) for r in errs))
    print(f"\n-> {out / 'step1_summary.csv'}\n-> {out / 'step2_summary.csv'}")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog="See the module docstring (top of this file) for details.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--joint-states", help="joint state topic (default: per robot)")
        p.add_argument("--wrench-topic", help="UR3e wrench topic "
                       "(default /force_torque_sensor_broadcaster/wrench)")
        p.add_argument("--urdf", help="override the robot's URDF (UR3e: use it instead of DH)")
        p.add_argument("--sg-window-ms", type=float, default=150.0,
                       help="Savitzky-Golay smoothing window (default 150)")
        p.add_argument("--threshold", type=float, default=idfit.DEFAULT_MOTION_THRESHOLD,
                       help="tip speed counted as moving, m/s (default 0.005)")
        p.add_argument("--out", default="impedance_results", help="output folder")

    p = sub.add_parser("overview", help="plot a bag and draft its segments CSV")
    p.add_argument("bag")
    p.add_argument("--robot", required=True, choices=list(idbag.ROBOTS))
    common(p)
    p.set_defaults(func=cmd_overview)

    p = sub.add_parser("fit", help="fit every labeled segment")
    p.add_argument("segments")
    common(p)
    p.add_argument("--wrench-frame", choices=["tool", "base"], default="tool",
                   help="frame the UR3e wrench is expressed in (default tool)")
    p.add_argument("--wrench-sign", type=float, default=1.0, choices=[1.0, -1.0],
                   help="-1 if a pull along +axis reads negative")
    p.add_argument("--tare-s", type=float, default=0.5,
                   help="hands-off seconds at each segment's end used to zero the wrench")
    p.add_argument("--hf-hz", type=float, default=10.0,
                   help="stability: power above this counts as chatter (default 10)")
    p.add_argument("--pose-tol-rad", type=float, default=0.15,
                   help="blank-pose rows whose starting joints all agree within this "
                        "(rad) count as the same pose (default 0.15)")
    p.set_defaults(func=cmd_fit)

    p = sub.add_parser("summary", help="step-1 and step-2 tables from results.csv")
    p.add_argument("results")
    p.add_argument("--out", help="output folder (default: next to results.csv)")
    p.add_argument("--tol", type=float, default=0.2,
                   help="oscillation-vs-F/T agreement counted as OK (default 0.2 = 20%%)")
    p.add_argument("--T", type=float, default=None,
                   help="spring update period for the passivity prediction "
                        "(default: median joint-state period)")
    p.set_defaults(func=cmd_summary)

    a = ap.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
