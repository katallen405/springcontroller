#!/usr/bin/env python3
"""
move_to_test_pose.py -- move the UR3e to a named pose from test_poses.yaml.

    python3 analysis/impedance_id/move_to_test_pose.py test_pose_1
    python3 analysis/impedance_id/move_to_test_pose.py test_pose_1 --dry-run

One FollowJointTrajectory goal on scaled_joint_trajectory_controller (so
position hold, not torque mode). Prints the planned move and asks before
sending it. No collision check: hand on the E-stop.

The robot has to be fully on: mode RUNNING (powered, brakes released), not
IDLE, with the driver's program running on it (speed scaling > 0; it isn't
if the driver was started while the robot was IDLE). In IDLE the trajectory controller still accepts the goal but nothing
moves, and wrist 3 can report a meaningless multi-turn angle (2026-12-01:
2973.7 rad, back to ~14.35 once powered on). The script checks the mode
with the driver's dashboard client and refuses otherwise.

Wrist 3 turns without limit, so the saved angle is only meaningful within
one turn: it goes to the equivalent angle nearest where it is now, instead
of unwinding whatever turns it has picked up since the pose was saved. The
other joints go to their saved angles. The move takes as long as the joint
with the furthest to go needs at --max-vel, and at least --min-time.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import yaml

POSES_FILE = Path(__file__).resolve().parent / "test_poses.yaml"

ROBOTS = {
    "ur3e": {
        "joint_prefix": "ur3e_",
        "joint_states": "/joint_states",
        "controller": "scaled_joint_trajectory_controller",
        "controller_manager": "/controller_manager",
        "dashboard": "/dashboard_client",
        "speed_scaling": "/speed_scaling_state_broadcaster/speed_scaling",
        "resend_program": "/io_and_status_controller/resend_robot_program",
        "continuous": {"wrist_3_joint"},
    },
}


def nearest_equivalent(target: float, current: float) -> float:
    """target + k*2pi for the integer k that puts it nearest current."""
    return target + 2 * math.pi * round((current - target) / (2 * math.pi))


def plan_move(current: dict, pose: dict, continuous: set,
              max_vel: float, min_time: float):
    """
    current: {unprefixed joint name: angle}. pose: a test_poses.yaml entry.
    Returns (targets in pose["joint_names"] order, duration s, rows for
    printing as (name, current, saved, target, delta)).
    """
    names, saved = pose["joint_names"], pose["joint_angles"]
    missing = [n for n in names if n not in current]
    if missing:
        raise ValueError(f"no joint state for {missing}")
    targets, rows = [], []
    for n, a in zip(names, saved):
        tgt = nearest_equivalent(a, current[n]) if n in continuous else float(a)
        targets.append(tgt)
        rows.append((n, current[n], float(a), tgt, tgt - current[n]))
    largest = max(abs(r[4]) for r in rows)
    return targets, max(min_time, largest / max_vel), rows


def load_pose(path: Path, robot: str, name: str) -> dict:
    poses = yaml.safe_load(path.read_text()).get(robot) or {}
    if name not in poses:
        raise SystemExit(f"No pose {name!r} for {robot} in {path} (have: {', '.join(poses)})")
    return poses[name]


def _strip(name: str, prefix: str) -> str:
    return name[len(prefix):] if name.startswith(prefix) else name


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog="See the module docstring for details.")
    ap.add_argument("pose", help="pose name in the poses file, e.g. test_pose_1")
    ap.add_argument("--robot", default="ur3e", choices=list(ROBOTS))
    ap.add_argument("--poses", type=Path, default=POSES_FILE)
    ap.add_argument("--max-vel", type=float, default=0.3,
                    help="rad/s for the joint with the furthest to go (default 0.3)")
    ap.add_argument("--min-time", type=float, default=4.0,
                    help="shortest move, s (default 4)")
    ap.add_argument("--dry-run", action="store_true", help="plan and print, don't move")
    ap.add_argument("-y", "--yes", action="store_true", help="don't ask before moving")
    a = ap.parse_args(argv)
    R = ROBOTS[a.robot]
    pose = load_pose(a.poses, a.robot, a.pose)

    import rclpy
    from rclpy.action import ActionClient
    from rclpy.node import Node
    from sensor_msgs.msg import JointState
    from std_msgs.msg import Float64
    from control_msgs.action import FollowJointTrajectory
    from controller_manager_msgs.srv import ListControllers
    from ur_dashboard_msgs.msg import RobotMode
    from ur_dashboard_msgs.srv import GetRobotMode
    from trajectory_msgs.msg import JointTrajectoryPoint

    rclpy.init()
    node = Node("move_to_test_pose")
    try:
        # Current joint angles
        msgs = []
        js_sub = node.create_subscription(JointState, R["joint_states"], msgs.append, 10)
        for _ in range(50):
            if msgs:
                break
            rclpy.spin_once(node, timeout_sec=0.1)
        # Joint states come at 500 Hz; left subscribed they swamp this
        # single-threaded node and its service/action replies time out.
        node.destroy_subscription(js_sub)
        if not msgs:
            raise SystemExit(f"No {R['joint_states']} in 5 s: is the UR driver running?")
        js = msgs[-1]
        current = {_strip(n, R["joint_prefix"]): p for n, p in zip(js.name, js.position)}

        targets, duration, rows = plan_move(current, pose, R["continuous"],
                                            a.max_vel, a.min_time)
        print(f"{a.pose}: move over {duration:.1f} s")
        print(f"  {'joint':16s} {'now':>10s} {'saved':>10s} {'target':>10s} {'delta':>9s}")
        for n, c, s, t, d in rows:
            note = "  (nearest equivalent; turns kept)" if n in R["continuous"] and \
                abs(t - s) > 1e-6 else ""
            print(f"  {n:16s} {c:10.4f} {s:10.4f} {t:10.4f} {d:+9.4f}{note}")
        if a.dry_run:
            return 0

        # Position hold?
        cm = node.create_client(ListControllers, f"{R['controller_manager']}/list_controllers")
        if not cm.wait_for_service(timeout_sec=3.0):
            raise SystemExit("controller_manager not reachable: is the UR driver running?")
        fut = cm.call_async(ListControllers.Request())
        rclpy.spin_until_future_complete(node, fut, timeout_sec=10.0)
        if fut.result() is None:
            raise SystemExit("controller_manager didn't answer list_controllers in 10 s.")
        states = {c.name: c.state for c in fut.result().controller}
        if states.get(R["controller"]) != "active":
            raise SystemExit(
                f"{R['controller']} is {states.get(R['controller'], 'not loaded')}: the arm is "
                "probably in torque mode. Switch back to position hold first:\n"
                f"  ros2 control switch_controllers --activate {R['controller']} "
                "--deactivate forward_effort_controller")

        # Fully on? (IDLE: goal accepted, nothing moves.)
        dash = node.create_client(GetRobotMode, f"{R['dashboard']}/get_robot_mode")
        if dash.wait_for_service(timeout_sec=3.0):
            fut = dash.call_async(GetRobotMode.Request())
            rclpy.spin_until_future_complete(node, fut, timeout_sec=10.0)
            m = fut.result()
            if m is None or not m.success:
                print("Warning: couldn't read the robot mode from the dashboard client.")
            elif m.robot_mode.mode != RobotMode.RUNNING:
                names = {v: k for k, v in vars(RobotMode).items()
                         if k.isupper() and isinstance(v, int)}
                raise SystemExit(
                    f"Robot mode is {names.get(m.robot_mode.mode, m.robot_mode.mode)}, not "
                    "RUNNING: power it on and release the brakes on the pendant "
                    "(in IDLE the goal is accepted but nothing moves).")
        else:
            print(f"Warning: {R['dashboard']}/get_robot_mode not available; "
                  "can't confirm the robot is powered on with brakes released.")

        # Speed scaling 0 = the driver's program isn't running on the robot (or
        # the pendant slider is at 0): goals are accepted and never progress.
        # Happens when the driver was started while the robot was still IDLE.
        scaling = []
        sc_sub = node.create_subscription(Float64, R["speed_scaling"],
                                          lambda m: scaling.append(m.data), 10)
        for _ in range(30):
            if scaling:
                break
            rclpy.spin_once(node, timeout_sec=0.1)
        node.destroy_subscription(sc_sub)
        if not scaling:
            print(f"Warning: no {R['speed_scaling']}; can't confirm the robot program is running.")
        elif scaling[-1] <= 0.0:
            raise SystemExit(
                "Speed scaling is 0: the driver's program isn't running on the robot (usual "
                "after starting the driver while the robot was IDLE), or the pendant's speed "
                "slider is at 0. Start the program (doesn't move the arm):\n"
                f"  ros2 service call {R['resend_program']} std_srvs/srv/Trigger\n"
                "or restart start_robot.launch.py now that the robot is on.")

        if not a.yes and input("Move? Hand on the E-stop. [y/N] ").strip().lower() != "y":
            print("Not moved.")
            return 1

        client = ActionClient(node, FollowJointTrajectory,
                              f"/{R['controller']}/follow_joint_trajectory")
        if not client.wait_for_server(timeout_sec=3.0):
            raise SystemExit(f"/{R['controller']}/follow_joint_trajectory not available")
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = [R["joint_prefix"] + n for n in pose["joint_names"]]
        pt = JointTrajectoryPoint()
        pt.positions = [float(t) for t in targets]
        pt.velocities = [0.0] * len(targets)
        pt.time_from_start.sec = int(duration)
        pt.time_from_start.nanosec = int((duration % 1) * 1e9)
        goal.trajectory.points = [pt]

        send = client.send_goal_async(goal)
        rclpy.spin_until_future_complete(node, send, timeout_sec=10.0)
        handle = send.result()
        if handle is None or not handle.accepted:
            raise SystemExit("Goal rejected (see the driver's log).")
        print("Moving...")
        res = handle.get_result_async()
        rclpy.spin_until_future_complete(node, res, timeout_sec=duration + 30.0)
        r = res.result()
        if r is None:
            raise SystemExit(
                f"No result after {duration + 30:.0f} s: the arm isn't following the goal. Check "
                "the pendant (robot RUNNING, brakes released, Remote Control, speed slider "
                "above 0) and the driver's log.")
        if r.result.error_code != 0:
            raise SystemExit(f"Move failed: error_code {r.result.error_code} "
                             f"{r.result.error_string}")
        print("Done.")
        return 0
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    sys.exit(main())
