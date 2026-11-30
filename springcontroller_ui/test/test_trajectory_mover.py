"""
TrajectoryMover (trajectory_mover.py) without a trajectory controller: the
pure helpers directly, and start_move / the goal lifecycle / abort_move
against a plain rclpy node with the action client replaced by a fake --
testing goal construction and status reporting, not IPC.
"""
from types import SimpleNamespace

import pytest
import rclpy
from action_msgs.msg import GoalStatus
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.node import Node

from springcontroller_ui.trajectory_mover import (
    TrajectoryMover,
    compute_move_duration,
    move_status_from_result,
)

# As the UR driver publishes them, tf_prefix included.
JOINTS = ["ur3e_shoulder_pan_joint", "ur3e_shoulder_lift_joint", "ur3e_elbow_joint",
          "ur3e_wrist_1_joint", "ur3e_wrist_2_joint", "ur3e_wrist_3_joint"]


# ---------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------

def test_duration_paced_by_largest_joint_move():
    assert compute_move_duration([0.0, 0.0], [0.3, -1.5], 0.3, 2.0) == pytest.approx(5.0)


def test_duration_never_below_minimum():
    assert compute_move_duration([0.0, 0.0], [0.01, 0.0], 0.3, 2.0) == 2.0


def test_move_status_from_result():
    assert move_status_from_result(GoalStatus.STATUS_SUCCEEDED, 0, "") == "SUCCEEDED"
    assert move_status_from_result(GoalStatus.STATUS_CANCELED, 0, "") == "ABORTED"
    assert move_status_from_result(GoalStatus.STATUS_ABORTED, -4, "path tolerance") == \
        "FAILED: path tolerance"
    assert move_status_from_result(GoalStatus.STATUS_SUCCEEDED, -5, "") == "FAILED: error_code -5"


# ---------------------------------------------------------------------
# TrajectoryMover with a fake action client
# ---------------------------------------------------------------------

@pytest.fixture(scope="module", autouse=True)
def ros_context():
    rclpy.init()
    yield
    rclpy.shutdown()


@pytest.fixture
def node():
    n = Node("test_trajectory_mover")
    yield n
    n.destroy_node()


class FakeActionClient:
    def __init__(self, server_up=True):
        self.server_up = server_up
        self.goals = []

    def wait_for_server(self, timeout_sec=None):
        return self.server_up

    def send_goal_async(self, goal):
        self.goals.append(goal)
        return SimpleNamespace(add_done_callback=lambda cb: None)


class Harness:
    def __init__(self, node, server_up=True):
        self.joint_state = (JOINTS, [0.0] * 6)
        self.move_statuses = []
        self.mover = TrajectoryMover(
            node, ReentrantCallbackGroup(),
            action_name="/test_jtc/follow_joint_trajectory",
            max_joint_vel=0.3,
            min_duration_sec=2.0,
            current_joint_state=lambda: self.joint_state,
            set_move_status=self.move_statuses.append,
            wait_for_future=lambda future, timeout: future,
        )
        self.client = FakeActionClient(server_up)
        self.mover._action_client = self.client


def test_start_move_builds_single_point_goal_with_driver_names(node):
    h = Harness(node)
    target = [0.0, -1.5, 0.0, 0.0, 0.0, 0.0]
    assert h.mover.start_move(target) is None
    goal = h.client.goals[-1]
    assert list(goal.trajectory.joint_names) == JOINTS
    assert len(goal.trajectory.points) == 1
    point = goal.trajectory.points[0]
    assert list(point.positions) == target
    assert list(point.velocities) == [0.0] * 6
    assert point.time_from_start.sec == 5 and point.time_from_start.nanosec == 0


def test_start_move_refuses_without_joint_state(node):
    h = Harness(node)
    h.joint_state = None
    err = h.mover.start_move([0.0] * 6)
    assert err is not None and "joint state" in err
    assert h.client.goals == []


def test_start_move_refuses_without_action_server(node):
    h = Harness(node, server_up=False)
    err = h.mover.start_move([0.0] * 6)
    assert err is not None and "unavailable" in err


def test_goal_lifecycle_reports_moving_then_result(node):
    h = Harness(node)
    result_cbs = []
    handle = SimpleNamespace(
        accepted=True,
        get_result_async=lambda: SimpleNamespace(add_done_callback=result_cbs.append),
    )
    h.mover._on_goal_response(SimpleNamespace(result=lambda: handle))
    assert h.move_statuses == ["MOVING"]
    assert h.mover._goal_handle is handle

    wrapped = SimpleNamespace(
        status=GoalStatus.STATUS_SUCCEEDED,
        result=SimpleNamespace(error_code=0, error_string=""),
    )
    result_cbs[0](SimpleNamespace(result=lambda: wrapped))
    assert h.move_statuses == ["MOVING", "SUCCEEDED"]
    assert h.mover._goal_handle is None


def test_rejected_goal(node):
    h = Harness(node)
    h.mover._on_goal_response(SimpleNamespace(result=lambda: SimpleNamespace(accepted=False)))
    assert h.move_statuses == ["REJECTED"]


def test_abort_with_no_move_is_ok(node):
    h = Harness(node)
    ok, msg = h.mover.abort_move()
    assert ok and "No move" in msg


def test_abort_cancels_active_goal(node):
    h = Harness(node)
    h.mover._goal_handle = SimpleNamespace(
        cancel_goal_async=lambda: SimpleNamespace(goals_canceling=[object()]))
    ok, msg = h.mover.abort_move()
    assert ok and "canceled" in msg


def test_abort_cancel_not_accepted(node):
    h = Harness(node)
    h.mover._goal_handle = SimpleNamespace(
        cancel_goal_async=lambda: SimpleNamespace(goals_canceling=[]))
    ok, _ = h.mover.abort_move()
    assert not ok
