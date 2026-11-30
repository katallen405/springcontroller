"""
trajectory_mover.py

Joint moves for a ros2_control arm (the UR3e): a single-point
FollowJointTrajectory goal on the position controller
(scaled_joint_trajectory_controller), the same controller torque-off
switches back to. study_control_panel_node uses this in place of a Kinova
bridge's move_to_joint_angles topic / move_status topic / abort_move
service when torque_backend is ros2_control and
ros2_control_trajectory_action is set.

Move status is reported through the node's set_move_status callback using
the strings the Kinova bridges publish (MOVING, SUCCEEDED, ABORTED,
FAILED: ...), so the node's move-start confirmation and the UI's
move-status display work unchanged.
"""
from __future__ import annotations

from typing import Callable, Optional

from action_msgs.msg import GoalStatus
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from rclpy.action import ActionClient
from trajectory_msgs.msg import JointTrajectoryPoint


def compute_move_duration(
    current: list[float], target: list[float], max_joint_vel: float, min_duration_sec: float,
) -> float:
    """Seconds for a straight joint-space move, paced by the joint that
    has to travel furthest at max_joint_vel (rad/s), never shorter than
    min_duration_sec."""
    largest = max((abs(t - c) for c, t in zip(current, target)), default=0.0)
    return max(min_duration_sec, largest / max_joint_vel)


def move_status_from_result(status: int, error_code: int, error_string: str) -> str:
    if status == GoalStatus.STATUS_SUCCEEDED and error_code == 0:
        return "SUCCEEDED"
    if status == GoalStatus.STATUS_CANCELED:
        return "ABORTED"
    detail = error_string or f"error_code {error_code}"
    return f"FAILED: {detail}"


def _to_duration(seconds: float) -> Duration:
    sec = int(seconds)
    return Duration(sec=sec, nanosec=int((seconds - sec) * 1e9))


class TrajectoryMover:
    def __init__(
        self,
        node,
        cb_group,
        *,
        action_name: str,
        max_joint_vel: float,
        min_duration_sec: float,
        current_joint_state: Callable[[], Optional[tuple[list[str], list[float]]]],
        set_move_status: Callable[[str], None],
        wait_for_future: Callable,
    ) -> None:
        self._action_name = action_name
        self._max_joint_vel = max_joint_vel
        self._min_duration = min_duration_sec
        self._current_joint_state = current_joint_state
        self._set_move_status = set_move_status
        self._wait_for_future = wait_for_future
        self._action_client = ActionClient(
            node, FollowJointTrajectory, action_name, callback_group=cb_group)
        self._goal_handle = None

    def start_move(self, angles: list[float]) -> Optional[str]:
        """Send the goal; returns an error message, or None once sent.
        MOVING / the final result arrive via set_move_status."""
        current = self._current_joint_state()
        if current is None:
            return "No recent joint state -- cannot plan the move duration."
        # The controller's own joint names, as the driver publishes them
        # (tf_prefix included), not the panel's unprefixed config names --
        # the trajectory controller rejects names it doesn't know.
        names, positions = current
        if not self._action_client.wait_for_server(timeout_sec=1.0):
            return f"{self._action_name} unavailable -- is the trajectory controller active?"

        duration = compute_move_duration(positions, angles, self._max_joint_vel, self._min_duration)
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = list(names)
        point = JointTrajectoryPoint()
        point.positions = [float(a) for a in angles]
        point.velocities = [0.0] * len(angles)
        point.time_from_start = _to_duration(duration)
        goal.trajectory.points = [point]

        future = self._action_client.send_goal_async(goal)
        future.add_done_callback(self._on_goal_response)
        return None

    def _on_goal_response(self, future) -> None:
        try:
            handle = future.result()
        except Exception as e:
            self._set_move_status(f"FAILED: {e}")
            return
        if not handle.accepted:
            self._set_move_status("REJECTED")
            return
        self._goal_handle = handle
        self._set_move_status("MOVING")
        handle.get_result_async().add_done_callback(self._on_result)

    def _on_result(self, future) -> None:
        self._goal_handle = None
        try:
            wrapped = future.result()
        except Exception as e:
            self._set_move_status(f"FAILED: {e}")
            return
        self._set_move_status(move_status_from_result(
            wrapped.status, wrapped.result.error_code, wrapped.result.error_string))

    def abort_move(self) -> tuple[bool, str]:
        handle = self._goal_handle
        if handle is None:
            return True, "No move in progress."
        resp = self._wait_for_future(handle.cancel_goal_async(), 2.0)
        if resp is None:
            return False, "Cancel request timed out."
        if not resp.goals_canceling:
            return False, "Trajectory controller did not accept the cancel."
        return True, "Move canceled."
