"""
move_to_test_pose.py's planning (no ROS): wrist 3 goes to the equivalent
angle nearest where it is, the rest to their saved angles, and the move is
paced by the joint with the furthest to go.
"""
import math
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "analysis", "impedance_id"))
import move_to_test_pose as mtp  # noqa: E402

POSE = {
    "joint_names": ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
                    "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"],
    "joint_angles": [-1.4330, -1.8534, 2.0664, 4.0170, -1.5315, 1.7864],
}
CONT = mtp.ROBOTS["ur3e"]["continuous"]


def test_nearest_equivalent():
    assert mtp.nearest_equivalent(14.3528, 2973.7376) == pytest.approx(2973.7325, abs=1e-3)
    assert mtp.nearest_equivalent(0.1, -0.1) == pytest.approx(0.1)
    assert mtp.nearest_equivalent(3.0, -3.0) == pytest.approx(3.0 - 2 * math.pi)


def test_plan_keeps_wrist3_turns():
    # wound 2 turns (as when the pose was recorded): stays wound, no unwinding
    now = dict(zip(POSE["joint_names"],
                   [-1.4289, -1.8413, 2.0663, 4.0364, -1.5383, 14.3529]))
    targets, _, _ = mtp.plan_move(now, POSE, CONT, max_vel=0.3, min_time=4.0)
    assert targets[5] == pytest.approx(14.3528, abs=1e-3)
    # 2026-12-01, robot still in IDLE: wrist 3 reported 2973.7376; even then
    # the plan only nudges it within its turn rather than spinning ~470 turns
    now["wrist_3_joint"] = 2973.7376
    targets, duration, rows = mtp.plan_move(now, POSE, CONT, max_vel=0.3, min_time=4.0)
    assert targets[5] == pytest.approx(2973.7325, abs=1e-3)
    assert targets[:5] == POSE["joint_angles"][:5]
    assert max(abs(r[4]) for r in rows) < 0.03
    assert duration == 4.0                                      # min_time


def test_plan_pace_and_missing_joint():
    now = dict(zip(POSE["joint_names"], [0.0, -1.8534, 2.0664, 4.0170, -1.5315, 1.7864]))
    _, duration, _ = mtp.plan_move(now, POSE, CONT, max_vel=0.3, min_time=4.0)
    assert duration == pytest.approx(1.4330 / 0.3)
    del now["elbow_joint"]
    with pytest.raises(ValueError, match="elbow_joint"):
        mtp.plan_move(now, POSE, CONT, max_vel=0.3, min_time=4.0)


def test_poses_file_entry_loads():
    pose = mtp.load_pose(mtp.POSES_FILE, "ur3e", "test_pose_1")
    assert pose["joint_names"] == POSE["joint_names"]
    assert abs(pose["joint_angles"][5]) <= math.pi        # wrist 3 saved unwound
    with pytest.raises(SystemExit, match="test_pose_9"):
        mtp.load_pose(mtp.POSES_FILE, "ur3e", "test_pose_9")
