"""
The per-robot configs (config/study_control_panel*.yaml): each one starts
the node and publishes a profile the UI can wire itself from, the UR3e's
ros2_control torque switch sends the right controller lists, and its
moves go through the trajectory controller with the same interlocks. Same
approach as test_orchestration_interlocks.py: _call_sync is monkeypatched,
no ROS graph or hardware.
"""
import json
import os

import pytest
import rclpy
import yaml
from rclpy.parameter import Parameter
from std_srvs.srv import Trigger
from controller_manager_msgs.msg import ControllerState
from controller_manager_msgs.srv import ListControllers, SwitchController
from sensor_msgs.msg import JointState

from springcontroller_ui.orchestration_node import (
    StudyControlPanelNode, resolve_joint_indices,
)
from springcontroller_interfaces.srv import CheckCollisionAtAngles
from springcontroller_ui_interfaces.srv import MoveToJointAngles

PKG_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
URDF_DIR = os.path.join(
    os.path.dirname(PKG_DIR), "springcontroller", "flat_urdf_files")
CONFIGS = {
    "gen3": "study_control_panel.yaml",
    "gen2": "study_control_panel_gen2.yaml",
    "ur3e": "study_control_panel_ur3e.yaml",
}


@pytest.fixture(scope="module", autouse=True)
def ros_context():
    rclpy.init()
    yield
    rclpy.shutdown()


def node_for(robot, tmp_path):
    with open(os.path.join(PKG_DIR, "config", CONFIGS[robot])) as f:
        params = yaml.safe_load(f)["study_control_panel_node"]["ros__parameters"]
    # Source-tree URDF (the configs point at the main checkout), no
    # /robot_description wait, and no writes outside tmp_path.
    params["urdf_path"] = os.path.join(URDF_DIR, os.path.basename(params["urdf_path"]))
    params["prefer_robot_description"] = False
    params["study_start_preset_path"] = str(tmp_path / "start.yaml")
    overrides = [Parameter(k, value=v) for k, v in params.items()]
    return StudyControlPanelNode(parameter_overrides=overrides)


@pytest.fixture(params=sorted(CONFIGS))
def any_robot_node(request, tmp_path):
    n = node_for(request.param, tmp_path)
    yield request.param, n
    n.destroy_node()


@pytest.fixture
def ur3e(tmp_path):
    n = node_for("ur3e", tmp_path)
    yield n
    n.destroy_node()


# ---------------------------------------------------------------------
# Every config starts, and its profile is self-consistent
# ---------------------------------------------------------------------

def test_profile_matches_config(any_robot_node):
    robot, node = any_robot_node
    p = node._robot_profile()
    json.dumps(p)  # must be publishable as-is
    assert p["robot"] == robot
    assert p["joint_names"] == node._joint_names
    assert node._arm.n_dof == len(p["joint_names"])
    assert p["features"]["torque"] is True
    assert p["torque_status_topic"]
    for preset in p["link_presets"].values():
        node._arm.validate_link_name(preset["link_name"])
    node._arm.validate_link_name(node._tip_link_name)


def test_ur3e_profile_points_at_its_own_torque_status(ur3e):
    p = ur3e._robot_profile()
    assert p["torque_status_topic"] == "/study_control_panel_node/torque_status"
    assert p["features"]["clear_faults"] is False
    assert p["features"]["gripper"] is True
    assert p["features"]["gripper_requires_torque_off"] is False


def test_gripper_wiring_per_robot(any_robot_node):
    robot, node = any_robot_node
    p = node._robot_profile()
    expected = {
        # robot: (command service, activate service, needs torque off)
        "gen3": ("/gen3_torque_control/gripper_command", "", True),
        "gen2": ("/gen2_torque_control/gripper_command", "/gen2_torque_control/gripper_activate", False),
        "ur3e": ("/hande_gripper/gripper_command", "/hande_gripper/activate", False),
    }[robot]
    assert (p["gripper_command_service"], p["gripper_activate_service"],
            p["features"]["gripper_requires_torque_off"]) == expected


# ---------------------------------------------------------------------
# Joint names: exact, or the UR driver's tf_prefix'd form
# ---------------------------------------------------------------------

def test_resolve_joint_indices_exact_and_prefixed():
    msg = ["ur3e_shoulder_pan_joint", "ur3e_elbow_joint", "wrist_1_joint"]
    idx, missing = resolve_joint_indices(msg, ["wrist_1_joint", "shoulder_pan_joint", "elbow_joint"])
    assert (idx, missing) == ([2, 0, 1], [])


def test_resolve_joint_indices_reports_missing_and_ambiguous():
    msg = ["a_joint_1", "b_joint_1"]
    idx, missing = resolve_joint_indices(msg, ["joint_1", "joint_2"])
    assert missing == ["joint_1", "joint_2"]


# ---------------------------------------------------------------------
# UR3e torque on/off = controller switch
# ---------------------------------------------------------------------

EFFORT = "forward_effort_controller"
POSITION = "scaled_joint_trajectory_controller"
TORQUE_OFF = {EFFORT: "inactive", POSITION: "active"}
TORQUE_ON = {EFFORT: "active", POSITION: "inactive"}


def _capture_switch(node, states=TORQUE_OFF, ok=True, message=""):
    """list_controllers answers with `states`; switch requests are recorded."""
    calls = []

    def fake(client, req, timeout_sec=None):
        if isinstance(req, ListControllers.Request):
            return ListControllers.Response(controller=[
                ControllerState(name=n, state=s) for n, s in states.items()])
        calls.append(req)
        resp = SwitchController.Response(ok=ok)
        if hasattr(resp, "message"):  # Jazzy+; Humble's response has only ok
            resp.message = message
        return resp

    node._call_sync = fake
    return calls


def test_ur3e_torque_on_activates_effort_controller(ur3e):
    calls = _capture_switch(ur3e, TORQUE_OFF)
    ok, msg = ur3e._set_torque(True)
    assert ok, msg
    (req,) = calls
    assert list(req.activate_controllers) == [EFFORT]
    assert list(req.deactivate_controllers) == [POSITION]
    assert req.strictness == SwitchController.Request.STRICT
    assert ur3e._torque_status_freshness.value == "ENABLED"


def test_ur3e_torque_off_restores_trajectory_controller(ur3e):
    calls = _capture_switch(ur3e, TORQUE_ON)
    ok, _ = ur3e._set_torque(False)
    assert ok
    assert list(calls[0].activate_controllers) == [POSITION]
    assert list(calls[0].deactivate_controllers) == [EFFORT]
    assert ur3e._torque_status_freshness.value == "DISABLED"


def test_ur3e_already_in_requested_state_skips_switch(ur3e):
    # A STRICT switch would refuse re-activating an active controller.
    calls = _capture_switch(ur3e, TORQUE_OFF)
    ok, msg = ur3e._set_torque(False)
    assert ok and "already" in msg
    assert calls == []
    assert ur3e._torque_status_freshness.value == "DISABLED"


def test_ur3e_switch_lists_only_controllers_that_change(ur3e):
    # Both inactive (e.g. after a protective stop): nothing to deactivate.
    calls = _capture_switch(ur3e, {EFFORT: "inactive", POSITION: "inactive"})
    ok, _ = ur3e._set_torque(True)
    assert ok
    assert list(calls[0].activate_controllers) == [EFFORT]
    assert list(calls[0].deactivate_controllers) == []


def test_ur3e_refused_switch_reports_and_keeps_status(ur3e):
    _capture_switch(ur3e, TORQUE_OFF, ok=False, message="interface claimed")
    ok, msg = ur3e._set_torque(True)
    assert not ok
    assert "refused" in msg
    if hasattr(SwitchController.Response(), "message"):
        assert "interface claimed" in msg
    assert ur3e._torque_status_freshness.value is None


def test_ur3e_unreachable_controller_manager(ur3e):
    ur3e._call_sync = lambda client, req, timeout_sec=None: None
    ok, msg = ur3e._set_torque(True)
    assert not ok
    assert "/controller_manager/switch_controller unavailable" in msg


def test_ur3e_controller_not_loaded(ur3e):
    calls = _capture_switch(ur3e, {POSITION: "active"})
    ok, msg = ur3e._set_torque(True)
    assert not ok
    assert EFFORT in msg
    assert calls == []


def test_ur3e_soft_estop_switches_torque_off_without_a_move_to_abort(ur3e):
    calls = _capture_switch(ur3e, TORQUE_ON)
    resp = ur3e._soft_estop_cb(Trigger.Request(), Trigger.Response())
    assert resp.success, resp.message
    assert list(calls[0].deactivate_controllers) == [EFFORT]


def test_ur3e_soft_estop_with_torque_already_off_succeeds(ur3e):
    calls = _capture_switch(ur3e, TORQUE_OFF)
    resp = ur3e._soft_estop_cb(Trigger.Request(), Trigger.Response())
    assert resp.success, resp.message
    assert calls == []


# ---------------------------------------------------------------------
# UR3e moves = FollowJointTrajectory goal (see test_trajectory_mover.py
# for the goal itself)
# ---------------------------------------------------------------------

def test_ur3e_profile_offers_trajectory_moves(ur3e):
    p = ur3e._robot_profile()
    assert p["features"]["move"] is True
    assert p["features"]["abort_move"] is True
    assert p["move_status_topic"] == "/study_control_panel_node/move_status"
    assert p["gripper_state_topic"] == "/hande_gripper/state"


def _collision_free(node):
    node._call_sync = lambda client, req, timeout_sec=None: CheckCollisionAtAngles.Response(
        in_collision=False, in_danger=False)


def test_ur3e_move_sends_trajectory_and_confirms_on_moving(ur3e):
    ur3e._torque_status_freshness.update("DISABLED", ur3e._now())
    _collision_free(ur3e)
    sent = []

    def start_move(angles):
        sent.append(angles)
        ur3e._set_move_status("MOVING")  # as the goal-accepted callback would
        return None

    ur3e._trajectory_mover.start_move = start_move
    req = MoveToJointAngles.Request(joint_angles_rad=[0.1] * 6)
    resp = ur3e._move_to_joint_angles_cb(req, MoveToJointAngles.Response())
    assert resp.success, resp.message
    assert sent == [[pytest.approx(0.1)] * 6]


def test_ur3e_move_error_reported_without_waiting(ur3e):
    ur3e._torque_status_freshness.update("DISABLED", ur3e._now())
    _collision_free(ur3e)
    ur3e._trajectory_mover.start_move = lambda angles: "action unavailable"
    req = MoveToJointAngles.Request(joint_angles_rad=[0.0] * 6)
    resp = ur3e._move_to_joint_angles_cb(req, MoveToJointAngles.Response())
    assert not resp.success
    assert "action unavailable" in resp.message and "NOT moving" in resp.message


def test_ur3e_move_refused_with_torque_on(ur3e):
    ur3e._torque_status_freshness.update("ENABLED", ur3e._now())
    ur3e._trajectory_mover.start_move = lambda angles: pytest.fail("no move expected")
    req = MoveToJointAngles.Request(joint_angles_rad=[0.0] * 6)
    resp = ur3e._move_to_joint_angles_cb(req, MoveToJointAngles.Response())
    assert not resp.success
    assert "Turn it off" in resp.message


def test_ur3e_current_joint_state_uses_driver_names(ur3e):
    msg = JointState(
        name=["ur3e_" + n for n in ur3e._joint_names][::-1],
        position=[float(i) for i in range(6)])
    ur3e._joint_state_freshness.update(msg, ur3e._now())
    names, positions = ur3e._current_joint_state()
    assert names == ["ur3e_" + n for n in ur3e._joint_names]
    assert positions == [5.0, 4.0, 3.0, 2.0, 1.0, 0.0]


# ---------------------------------------------------------------------
# Candle move + zero torque sensors (Gen2 only for now)
# ---------------------------------------------------------------------

def test_candle_and_zero_torque_wiring_per_robot(any_robot_node):
    robot, node = any_robot_node
    p = node._robot_profile()
    expected = {
        # robot: (candle move, zero torque sensors service)
        "gen3": (False, ""),
        "gen2": (True, "/gen2_torque_control/zero_torque_sensors"),
        "ur3e": (False, ""),
    }[robot]
    assert (p["features"]["candle"], p["zero_torque_sensors_service"]) == expected
    assert p["features"]["zero_torque_sensors"] is bool(expected[1])


@pytest.fixture
def gen2(tmp_path):
    n = node_for("gen2", tmp_path)
    yield n
    n.destroy_node()


def test_gen2_move_to_candle_moves_every_joint_to_pi(gen2):
    gen2._torque_status_freshness.update("DISABLED", gen2._now())
    moves = []
    gen2._move_to_joint_angles = lambda angles: (moves.append(angles), (True, "ok"))[1]
    resp = gen2._move_to_candle_cb(Trigger.Request(), Trigger.Response())
    assert resp.success, resp.message
    assert moves == [[pytest.approx(3.141592653589793)] * 7]


def test_gen2_move_to_candle_refused_with_torque_on(gen2):
    gen2._torque_status_freshness.update("ENABLED", gen2._now())
    gen2._move_to_joint_angles = lambda angles: pytest.fail("no move expected")
    resp = gen2._move_to_candle_cb(Trigger.Request(), Trigger.Response())
    assert not resp.success
    assert "Turn it off" in resp.message


def test_move_to_candle_refused_without_candle_pose(ur3e):
    ur3e._torque_status_freshness.update("DISABLED", ur3e._now())
    ur3e._move_to_joint_angles = lambda angles: pytest.fail("no move expected")
    resp = ur3e._move_to_candle_cb(Trigger.Request(), Trigger.Response())
    assert not resp.success
    assert "No candle pose" in resp.message
