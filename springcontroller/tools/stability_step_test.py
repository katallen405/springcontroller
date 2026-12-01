#!/usr/bin/env python3
"""Step-response test of the Gen2 trajectory spring, walking up a gain ladder.

Usage (robot launched with gen2_spring.launch.py start_bridge:=true, torque
enabled, arm at the procedure's START pose, hand on the E-STOP):
    ~/.springcontroller_venv/bin/python springcontroller/tools/stability_step_test.py
    ... --ladder 60:5,80:5 --axes z      # gentle pass
    ... --force 8 | --step 0.05          # step size: by spring force (default) or fixed
    ... --no-prompt                      # don't wait for Enter between levels

Steps are sized by spring force, not distance: the Gen2's joints need about
5 N at the gripper to break away (2026-12 impedance tests), so a 1.5 cm step
at 60 N/m (0.9 N) doesn't move the arm at all. Default --force 8 N: the step
is 8 N / stiffness (13 cm at 60 N/m, 8 cm at 100, 5.3 cm at 150), capped at
--max-step. Each step goes +x, +y or +z (up / towards the base from START)
and back.

For each stiffness:damping level (default 60:5, 80:5, 100:5, 100:10, 150:5):
  1. checks it with the Gen2 stability model (tools/gen2_stability_model.py)
     at the arm's current pose and skips levels predicted unstable (unless
     --allow-predicted-unstable; the watchdog still guards them);
  2. sets the gains live (trajectory_spring.stiffness / damping);
  3. holds the current gripper point, then for each axis moves the anchor out
     and back, each move timed from where the gripper actually is so its
     min-jerk peak stays at 80 % of the anchor speed limit, watching --watch s
     after each;
  4. from the TF gripper position at 100 Hz: how far the arm travelled (% of
     the step) and where it came to rest (static error: friction), overshoot
     past the target, settling (within 2 mm of where it rests) and the
     ringing about the rest point over the last second (mm RMS, Hz).
During the test the follower's pause limit is raised above the force cap and
its goal tolerance set to the cap, so every move runs to the end; they and the
gains are restored afterwards, also on Ctrl-C.
The ladder stops at the first oscillation-watchdog trip or aborted goal.
Results print as a table and are saved as JSON (--out, default
~/gen2_bags/step_test_<time>.json), to compare with the model
(docs/gen2_stability_analysis.md). Procedure: docs/gen2_hardware_test_procedure.md.

Plain-Python helpers at the top are tested in test/test_stability_step_test.py.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

MIN_JERK_PEAK = 1.875
SPEED_MARGIN = 0.8          # plan moves at 80 % of the anchor speed limit
TEST_LIMITS = {             # follower limits during the test (restored after)
    "trajectory_spring.pause_force_n": 50.0,
    "trajectory_spring.goal_force_tolerance_n": None,   # = max_force (always met)
}


# ── plain-Python helpers ──────────────────────────────────────────────────────

def parse_ladder(text: str) -> list[tuple[float, float]]:
    levels = []
    for pair in text.split(","):
        k, b = (float(v) for v in pair.split(":"))
        if k <= 0 or b < 0:
            raise ValueError(f"bad level {pair!r}: stiffness > 0, damping >= 0")
        levels.append((k, b))
    return levels


def step_size(stiffness: float, force_n: float, fixed: float | None = None,
              max_step: float = 0.15) -> float:
    """Step length (m): fixed if given, else force / stiffness; capped."""
    return min(fixed if fixed else force_n / stiffness, max_step)


def step_targets(start, step: float, axes: str) -> list[dict]:
    """Out-and-back targets along each axis from the gripper point `start`."""
    start = np.asarray(start, dtype=float)
    moves = []
    for ax in axes:
        e = np.zeros(3)
        e["xyz".index(ax)] = 1.0
        moves.append({"label": f"+{ax}", "target": (start + step * e).tolist()})
        moves.append({"label": f"+{ax} back", "target": start.tolist()})
    return moves


def move_duration(frm, target, max_speed: float, min_s: float = 0.3) -> float:
    """Shortest min-jerk time whose peak speed is SPEED_MARGIN x max_speed."""
    d = float(np.linalg.norm(np.subtract(target, frm)))
    return max(min_s, MIN_JERK_PEAK * d / (SPEED_MARGIN * max_speed))


def peak_speed(frm, target, duration: float) -> float:
    return MIN_JERK_PEAK * float(np.linalg.norm(np.subtract(target, frm))) / duration


def analyse_step(t, pos, start, target, t_move_end: float, settle_mm: float = 2.0) -> dict:
    """Step response from gripper samples (t, xyz); start = gripper at send.

    travel_pct: how far it got along the step at rest, % of the step.
    short_mm: how far short of the target it rests, along the step
        (negative: past it). Up vs down differences show a gravity error.
    overshoot_pct: furthest travel past the target, % of the step.
    settle_s: time after the anchor stopped until the gripper stays within
        settle_mm of where it comes to rest (None: still moving at the end).
    ring_mm / ring_hz: RMS motion about the rest point over the last second,
        and its dominant frequency along the step."""
    t = np.asarray(t, float)
    pos = np.asarray(pos, float)
    start, target = np.asarray(start, float), np.asarray(target, float)
    d = target - start
    size = float(np.linalg.norm(d))
    u = d / size
    along = (pos - start) @ u                     # 0 at start, size at target
    after = t >= t_move_end
    last = t >= t[-1] - 1.0
    rest = pos[last].mean(axis=0)
    overshoot = max(0.0, float(np.max(along[after]) - size)) / size * 100 if after.any() else 0.0
    dev = np.linalg.norm(pos - rest, axis=1) * 1000
    settle = None
    for i in np.where(after & (t <= t[-1] - 0.5))[0]:     # settled for >= 0.5 s
        if np.all(dev[i:] <= settle_mm):
            settle = float(t[i] - t_move_end)
            break
    ring = float(np.sqrt(np.mean(dev[last] ** 2)))
    x = along[last] - along[last].mean()
    hz = 0.0
    if len(x) > 8 and np.ptp(x) > 2e-4:
        dt = float(np.median(np.diff(t[last])))
        f = np.fft.rfftfreq(len(x), d=dt)
        hz = float(f[np.argmax(np.abs(np.fft.rfft(x))[1:]) + 1])
    return {"step_mm": round(size * 1000, 1),
            "travel_pct": round(float((rest - start) @ u) / size * 100, 1),
            "short_mm": round((size - float((rest - start) @ u)) * 1000, 1),
            "overshoot_pct": round(overshoot, 1),
            "settle_s": None if settle is None else round(settle, 2),
            "ring_mm": round(ring, 2), "ring_hz": round(hz, 1)}


# ── ROS runner ────────────────────────────────────────────────────────────────

class Stop(Exception):
    pass


def run(args) -> int:
    import threading

    import rclpy
    from builtin_interfaces.msg import Duration
    from geometry_msgs.msg import Point
    from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
    from rcl_interfaces.srv import GetParameters, SetParameters
    from rclpy.action import ActionClient
    from rclpy.executors import MultiThreadedExecutor
    from rclpy.node import Node
    from rclpy.time import Time
    from sensor_msgs.msg import JointState
    from std_msgs.msg import String
    from tf2_ros import Buffer, TransformListener
    from springcontroller_interfaces.action import FollowAnchorPath

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import gen2_stability_model as model                                  # noqa: E402

    class Runner(Node):
        def __init__(self):
            super().__init__("stability_step_test")
            self.tf = Buffer()
            self._tfl = TransformListener(self.tf, self)
            self.params = self.create_client(SetParameters, "/virtual_spring_node/set_parameters")
            self.get_params = self.create_client(GetParameters,
                                                 "/virtual_spring_node/get_parameters")
            self.action = ActionClient(self, FollowAnchorPath,
                                       "/spring_trajectory_controller/follow_anchor_path")
            self.state, self.q, self.torque, self.goal = None, None, None, None
            self.create_subscription(String, "/virtual_spring_node/trajectory/state",
                                     lambda m: setattr(self, "state", json.loads(m.data)), 10)
            self.create_subscription(JointState, args.joint_states,
                                     lambda m: setattr(self, "q", m), 10)
            self.create_subscription(String, "/gen2_torque_control/status",
                                     lambda m: setattr(self, "torque", m.data), 10)

        def log(self, text):
            print(f"[step_test] {text}", flush=True)
            self.get_logger().info(f"step_test: {text}")

        def wait(self, fut, timeout, what):
            end = time.monotonic() + timeout
            while not fut.done():
                if time.monotonic() > end:
                    raise Stop(f"No answer from {what} within {timeout:.0f} s.")
                time.sleep(0.01)
            return fut.result()

        def set_params(self, values: dict):
            if not self.params.wait_for_service(timeout_sec=3.0):
                raise Stop("virtual_spring_node parameters not reachable.")
            req = SetParameters.Request()
            for name, v in values.items():
                req.parameters.append(Parameter(name=name, value=ParameterValue(
                    type=ParameterType.PARAMETER_DOUBLE, double_value=float(v))))
            res = self.wait(self.params.call_async(req), 3.0, "set_parameters")
            bad = [r.reason for r in res.results if not r.successful]
            if bad:
                raise Stop(f"Parameters refused: {bad}")
            time.sleep(0.2)

        def read_params(self, names):
            if not self.get_params.wait_for_service(timeout_sec=3.0):
                raise Stop("virtual_spring_node parameters not reachable.")
            req = GetParameters.Request(names=list(names))
            res = self.wait(self.get_params.call_async(req), 3.0, "get_parameters")
            out = {}
            for n, v in zip(names, res.values):
                if v.type == ParameterType.PARAMETER_DOUBLE:
                    out[n] = v.double_value
                elif v.type == ParameterType.PARAMETER_INTEGER:
                    out[n] = float(v.integer_value)
                else:
                    raise Stop(f"{n} is not set on virtual_spring_node (rebuilt?).")
            return out

        def set_gains(self, k, b):
            self.set_params({"trajectory_spring.stiffness": k, "trajectory_spring.damping": b})

        def gripper(self, at=None):
            tf = self.tf.lookup_transform(args.base_frame, args.link, at or Time())
            v = tf.transform.translation
            return np.array([v.x, v.y, v.z])

        def trips(self):
            return ((self.state or {}).get("watchdog") or {}).get("trips", 0)

        def move(self, target, duration):
            goal = FollowAnchorPath.Goal()
            goal.header.frame_id = args.base_frame
            goal.points = [Point(x=float(target[0]), y=float(target[1]), z=float(target[2]))]
            goal.times = [Duration(sec=int(duration), nanosec=int((duration % 1) * 1e9))]
            if not self.action.wait_for_server(timeout_sec=3.0):
                raise Stop("FollowAnchorPath server not available.")
            handle = self.wait(self.action.send_goal_async(goal), 3.0, "the action server")
            if not handle.accepted:
                raise Stop("Goal rejected.")
            self.goal = handle
            res = self.wait(handle.get_result_async(), duration + 30.0, "the trajectory").result
            self.goal = None
            return res

        def samples(self, t0, t_end):
            ts, ps = [], []
            for i in range(int((t_end - t0).nanoseconds / 1e7)):
                try:
                    ps.append(self.gripper(Time(nanoseconds=t0.nanoseconds + i * 10_000_000)))
                    ts.append(i * 0.01)
                except Exception:
                    continue
            return ts, ps

    rclpy.init()
    node = Runner()
    ex = MultiThreadedExecutor()
    ex.add_node(node)
    threading.Thread(target=ex.spin, daemon=True).start()
    levels = parse_ladder(args.ladder)
    results, original, limits0 = [], None, None
    try:
        end = time.monotonic() + 3.0
        while (node.state is None or node.q is None) and time.monotonic() < end:
            time.sleep(0.05)
        if node.torque != "ENABLED":
            raise Stop(f"Torque control is {node.torque or 'unknown'}; enable it first.")
        trk = ((node.state or {}).get("springs") or {}).get("tracking") or {}
        if not trk:
            raise Stop("No ~/trajectory/state from virtual_spring_node (springcontroller "
                       "rebuilt and running?).")
        if (node.state.get("watchdog") or {}).get("softened"):
            raise Stop("The oscillation watchdog has softened the spring; release the "
                       "trajectory hold or set the gains first, then rerun.")
        original = (trk["stiffness"], trk["damping"])
        limits0 = node.read_params(list(TEST_LIMITS))
        test_limits = {k: (v if v is not None else trk["max_force"])
                       for k, v in TEST_LIMITS.items()}
        node.set_params(test_limits)
        node.log(f"current gains {original[0]:g} N/m / {original[1]:g} N*s/m; ladder {levels}; "
                 f"steps {'%.0f mm' % (args.step * 1000) if args.step else '%g N' % args.force}; "
                 f"limits for the test {test_limits} (were {limits0})")
        names = list(node.q.name)
        q_now = [node.q.position[names.index(f"j2s7s300_joint_{i}")] for i in range(1, 8)]
        start = node.gripper()
        for k, b in levels:
            swing, _ = model.simulate(q_now, model.gains(k, b),
                                      delay_ticks=int(round(args.delay_ms / 10)))
            predicted = "unstable" if swing > 1.0 else "stable"
            step = step_size(k, args.force, args.step, args.max_step)
            node.log(f"level {k:g}/{b:g}: model predicts {predicted} at this pose; "
                     f"step {step * 1000:.0f} mm ({k * step:.1f} N)")
            if predicted == "unstable" and not args.allow_predicted_unstable:
                node.log("  skipped (predicted unstable; --allow-predicted-unstable to try)")
                results.append({"stiffness": k, "damping": b, "predicted": predicted,
                                "skipped": True})
                continue
            if not args.no_prompt and input(f"Run level {k:g}/{b:g}? [Enter = go, q = stop] "
                                            ).strip().lower() == "q":
                break
            node.set_gains(k, b)
            trips0 = node.trips()
            node.move(start, move_duration(node.gripper(), start, args.max_speed, 2.0))
            time.sleep(1.0)                                    # hold here first
            level = {"stiffness": k, "damping": b, "predicted": predicted,
                     "step_m": step, "steps": []}
            stop = None
            for mv in step_targets(start, step, args.axes):
                frm = node.gripper()
                dur = move_duration(frm, mv["target"], args.max_speed)
                t0 = node.get_clock().now()
                res = node.move(mv["target"], dur)
                time.sleep(args.watch)
                ts, ps = node.samples(t0, node.get_clock().now())
                a = analyse_step(ts, ps, frm, mv["target"], dur)
                a.update(label=mv["label"], duration_s=round(dur, 2), result=res.error_code)
                level["steps"].append(a)
                node.log(f"  {mv['label']:8}: {a['step_mm']:5.0f} mm in {dur:.1f} s, travel "
                         f"{a['travel_pct']:5.1f} %, rests {abs(a['short_mm']):5.1f} mm "
                         f"{'short' if a['short_mm'] >= 0 else 'past'}, "
                         f"overshoot {a['overshoot_pct']:4.1f} %, settle {a['settle_s']} s, "
                         f"ring {a['ring_mm']:.2f} mm @ {a['ring_hz']} Hz")
                if node.trips() > trips0:
                    stop = "oscillation watchdog tripped"
                elif res.error_code != 0:
                    stop = f"goal ended: {res.error_string}"
                if stop:
                    break
            level["stopped"] = stop
            results.append(level)
            if stop:
                node.log(f"stopping the ladder at {k:g}/{b:g}: {stop}")
                break
        return 0
    except (Stop, KeyboardInterrupt) as exc:
        if node.goal is not None:
            node.goal.cancel_goal_async()
            time.sleep(0.3)
        node.log(f"stopped: {'Ctrl-C' if isinstance(exc, KeyboardInterrupt) else exc}")
        return 1
    finally:
        for what, values in (("gains", None if original is None else {
                "trajectory_spring.stiffness": original[0],
                "trajectory_spring.damping": original[1]}), ("limits", limits0)):
            if not values:
                continue
            try:
                node.set_params(values)
                node.log(f"{what} restored: {values}")
            except Stop as exc:
                print(f"COULD NOT restore {what} ({exc}); set them by hand:")
                for n, v in values.items():
                    print(f"  ros2 param set /virtual_spring_node {n} {v}")
        if results:
            out = Path(args.out or os.path.expanduser(
                f"~/gen2_bags/step_test_{time.strftime('%Y_%m_%d-%H_%M_%S')}.json"))
            out.write_text(json.dumps({"ladder": args.ladder, "force_n": args.force,
                                       "fixed_step_m": args.step, "axes": args.axes,
                                       "levels": results}, indent=1))
            print(f"\nResults: {out}")
            for lv in results:
                if lv.get("skipped"):
                    print(f"  {lv['stiffness']:g}/{lv['damping']:g}: skipped (model: unstable)")
                    continue
                st = lv["steps"]
                worst = max(st, key=lambda s: s["ring_mm"]) if st else {}
                print(f"  {lv['stiffness']:g}/{lv['damping']:g} ({lv['step_m'] * 1000:.0f} mm): "
                      f"travel {min((s['travel_pct'] for s in st), default=0):.0f}-"
                      f"{max((s['travel_pct'] for s in st), default=0):.0f} %, max overshoot "
                      f"{max((s['overshoot_pct'] for s in st), default=0):.0f} %, worst ringing "
                      f"{worst.get('ring_mm', 0):.2f} mm @ {worst.get('ring_hz', 0)} Hz"
                      + (f"  STOPPED: {lv['stopped']}" if lv.get("stopped") else ""))
        ex.shutdown()
        node.destroy_node()
        rclpy.shutdown()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ladder", default="60:5,80:5,100:5,100:10,150:5",
                    help="stiffness:damping levels, in order")
    ap.add_argument("--force", type=float, default=8.0,
                    help="N: step = force / stiffness (8; breakaway is ~5 N)")
    ap.add_argument("--step", type=float, help="m: fixed step instead of --force")
    ap.add_argument("--max-step", type=float, default=0.15, help="m (0.15)")
    ap.add_argument("--axes", default="xyz")
    ap.add_argument("--watch", type=float, default=3.0, help="s watched after each move")
    ap.add_argument("--delay-ms", type=int, default=60, help="loop delay for the model check")
    ap.add_argument("--allow-predicted-unstable", action="store_true")
    ap.add_argument("--no-prompt", action="store_true")
    ap.add_argument("--max-speed", type=float, default=0.10,
                    help="the node's trajectory_spring.max_ee_speed_mps")
    ap.add_argument("--base-frame", default="world")
    ap.add_argument("--link", default="j2s7s300_ee_link")
    ap.add_argument("--joint-states", default="/gen2/joint_states_lowlevel")
    ap.add_argument("--out")
    args = ap.parse_args(argv)
    parse_ladder(args.ladder)
    if not set(args.axes) <= set("xyz") or not args.axes:
        ap.error("--axes: some of x, y, z")
    if not 0.0 < args.max_step <= 0.20:
        ap.error("--max-step must be at most 0.20 m")
    if args.step is not None and not 0.002 <= args.step <= args.max_step:
        ap.error("--step must be 2 mm to --max-step")
    if not 0.0 < args.force <= 10.0:
        ap.error("--force must be 0-10 N (the launch's max_force)")
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
