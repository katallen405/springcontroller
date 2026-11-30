#!/usr/bin/env python3
"""
orchestration_node.py

Backend node for the study control panel UI (springcontroller_ui). Wraps
the handful of operations that a browser-side roslibjs client can't safely
do as a plain 1:1 service passthrough over rosbridge: enabling/disabling
torque control (gen3_torque_control's kinova_torque_control_node) with a
safety-status check, a soft e-stop that also aborts any in-flight move,
moving to/capturing a saved "study start" joint-angle preset (via
gen3_torque_control's move_to_joint_angles, collision-gated against
virtual_spring_node's ~/check_collision_at), resolving forward kinematics
for the spring panel, and resetting springs back to a single anchor at the
arm's current tip position.

Position moves never go through ros2_kortex/kortex_bringup -- that driver
and gen3_torque_control both open independent Kortex sessions and fight
over the arm-global servoing mode if run at the same time against real
hardware (see gen3_ros2_kortex_coexistence in project memory).
"Position control" in this file means "torque disabled, arm holding
position via SINGLE_LEVEL_SERVOING," not a separate ros2_control
controller.

Everything else the UI needs (add_spring, remove_spring, direct torque-off,
live spring/status displays) is a plain 1:1 service/topic call the frontend
makes straight to gen3_torque_control / virtual_spring_node over rosbridge
-- this node only exists for the pieces that need sequencing, forward
kinematics, or local file state.

Concurrency note: several service callbacks here make blocking calls to
*other* services/actions and need to wait for their result without
deadlocking this node's own executor. This node must be spun with a
MultiThreadedExecutor (see main() below) and all service servers use a
ReentrantCallbackGroup, so that while one callback is busy-waiting on
`_wait_for_future`, other executor threads remain free to process the
response that future is waiting on.
"""
from __future__ import annotations

import json
import os
import time
from typing import Optional

import numpy as np
import rclpy
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.exceptions import ParameterUninitializedException
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy

from std_msgs.msg import String, Float64MultiArray
from std_srvs.srv import SetBool, Trigger
from sensor_msgs.msg import JointState
from geometry_msgs.msg import PointStamped
from rcl_interfaces.srv import GetParameters
from rcl_interfaces.msg import ParameterType
from controller_manager_msgs.srv import ListControllers, SwitchController

from springcontroller.urdf_arm_configuration import URDFArmConfiguration
from springcontroller_interfaces.srv import AddSpring, RemoveSpring, CheckCollisionAtAngles
from springcontroller_ui_interfaces.srv import (
    AssignConditionOrder,
    EnableTorqueControl,
    FinalizeStudyConditions,
    GetLinkPose,
    ListLinkNames,
    LogEvent,
    MoveToJointAngles,
    PreviewWorkspaceCenter,
)

from springcontroller_ui.study_start_preset import load_preset, save_preset
from springcontroller_ui.trajectory_mover import TrajectoryMover
from springcontroller_ui.study_workspace_config import (
    assign_condition_order,
    compute_candidate_center,
    compute_condition_params,
    compute_eye_location,
    describe_candidate_center,
    log_event,
    log_measurement,
    validate_participant_id,
    write_condition_yaml,
)


def fetch_robot_description(node: Node, timeout_sec: float) -> Optional[str]:
    """Latched /robot_description, or None if nothing arrives in time.
    Copy of virtual_spring_node.fetch_robot_description (importing that
    module drags in its plotting dependencies)."""
    description = None

    def cb(msg: String) -> None:
        nonlocal description
        description = msg.data

    qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                     reliability=ReliabilityPolicy.RELIABLE)
    sub = node.create_subscription(String, "/robot_description", cb, qos)
    deadline = time.monotonic() + timeout_sec
    while description is None and time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.1)
    node.destroy_subscription(sub)
    return description


def resolve_joint_indices(msg_names: list[str], wanted: list[str]) -> tuple[list[int], list[str]]:
    """Index of each `wanted` name in a JointState's names: an exact match,
    else the one name ending in it (the UR driver's tf_prefix turns
    "elbow_joint" into "ur3e_elbow_joint" -- same rule as torque_relay).
    Returns (indices, missing); indices is only complete when missing is
    empty."""
    indices, missing = [], []
    for name in wanted:
        if name in msg_names:
            indices.append(msg_names.index(name))
            continue
        candidates = [i for i, m in enumerate(msg_names) if m.endswith(name)]
        if len(candidates) == 1:
            indices.append(candidates[0])
        else:
            missing.append(name)
    return indices, missing


class _Freshness:
    """Tracks the last time a cached value was received, so callers can ask
    'is this actually alive right now' instead of trusting a value that may
    be arbitrarily old (or never arrived) because the publishing process
    isn't running."""

    def __init__(self) -> None:
        self.value = None
        self._stamp: Optional[float] = None

    def update(self, value, now: float) -> None:
        self.value = value
        self._stamp = now

    def is_fresh(self, now: float, max_age_sec: float) -> bool:
        return self._stamp is not None and (now - self._stamp) <= max_age_sec

    def stamp(self) -> Optional[float]:
        return self._stamp


class StudyControlPanelNode(Node):
    def __init__(self, **node_kwargs) -> None:
        super().__init__("study_control_panel_node", **node_kwargs)

        # ------------------------------------------------------------
        # Parameters
        # ------------------------------------------------------------
        # Which arm this panel drives. Everything robot-specific below is
        # its own parameter (see config/study_control_panel_<robot>.yaml);
        # these few only label things for the operator and pick the
        # torque on/off mechanism.
        self.declare_parameter("robot", "gen3")
        self.declare_parameter("robot_label", "Kinova Gen3")
        self.declare_parameter("spring_launch_file", "gen3_spring.launch.py")
        # Named in "is X running?" messages, and matched against
        # virtual_spring_node's "<name> UNREACHABLE" safety-status suffix
        # (its own torque_bridge_name param) by the UI.
        self.declare_parameter("torque_bridge_name", "gen3_torque_control")
        # "bridge": a Kinova bridge's SetBool ~/enable + String ~/status
        # (torque_enable_service / torque_status_topic).
        # "ros2_control": torque on = activate ros2_control_effort_controller
        # and deactivate ros2_control_position_controller via
        # controller_manager's switch_controller (the UR3e, where
        # torque_relay feeds forward_effort_controller); off = the reverse,
        # leaving the arm holding position under the trajectory controller.
        # The ENABLED/DISABLED state is polled from list_controllers and
        # republished on ~/torque_status.
        self.declare_parameter("torque_backend", "bridge")
        self.declare_parameter("controller_manager", "/controller_manager")
        self.declare_parameter("ros2_control_effort_controller", "forward_effort_controller")
        self.declare_parameter("ros2_control_position_controller", "scaled_joint_trajectory_controller")
        self.declare_parameter("ros2_control_poll_sec", 0.5)
        # ros2_control backend only: joint moves (move_to_joint_angles,
        # study start, candle) as a single-point FollowJointTrajectory goal
        # on the position controller's action -- see trajectory_mover.py.
        # "" = no moves. The joint with the furthest to go moves at
        # move_max_joint_vel (rad/s); no move takes less than
        # min_move_duration_sec.
        self.declare_parameter("ros2_control_trajectory_action", "")
        self.declare_parameter("move_max_joint_vel", 0.3)
        self.declare_parameter("min_move_duration_sec", 2.0)
        # Straight-to-the-driver services the UI calls itself (not through
        # this node). "" = this robot has none; the UI greys out the button.
        self.declare_parameter("gripper_command_service", "/gen3_torque_control/gripper_command")
        self.declare_parameter("clear_faults_service", "/gen3_torque_control/clear_faults")
        # Trigger that activates (calibrates) the gripper; "" = none needed.
        self.declare_parameter("gripper_activate_service", "")
        # JSON String status topic shown under the gripper buttons
        # (hande_gripper_node's ~/state); "" = none.
        self.declare_parameter("gripper_state_topic", "")
        # True when the gripper only moves with torque control off (Kortex),
        # so the UI drops out of torque control around a gripper command.
        self.declare_parameter("gripper_requires_torque_off", True)
        # Trigger that zeroes the arm's joint torque sensors (Gen2:
        # gen2_torque_control/zero_torque_sensors, which itself refuses
        # unless the arm is still, in the candle pose, with torque off).
        # "" = none.
        self.declare_parameter("zero_torque_sensors_service", "")
        self.declare_parameter("meshcat_url", "http://localhost:7101/static/")
        # JSON object {preset_name: {"link_name": ..., "local_point": [x,y,z]}}
        # for the UI's link dropdowns (a ROS parameter can't hold a dict).
        self.declare_parameter("ui_link_presets", "{}")
        # Links the UI never offers as a spring attachment (regex, "" = none).
        self.declare_parameter("ui_excluded_link_pattern", "robotiq")
        # Any of the move/torque names below may be "" when the robot has no
        # such interface; the matching service then refuses with a message
        # instead of creating a client for an invalid topic name.
        self.declare_parameter("torque_enable_service", "/gen3_torque_control/enable")
        self.declare_parameter("torque_status_topic", "/gen3_torque_control/status")
        # Position moves go through gen3_torque_control's own
        # move_to_joint_angles/move_status/abort_move, not kortex_bringup's
        # joint_trajectory_controller -- the two drivers can't run
        # simultaneously against real hardware (both open independent
        # Kortex sessions and fight over the arm-global servoing mode; see
        # gen3_ros2_kortex_coexistence in project memory). check_collision_at
        # is the same pre-flight gate test/move_to_joint_angles.py uses.
        self.declare_parameter("move_to_joint_angles_topic", "/gen3_torque_control/move_to_joint_angles")
        self.declare_parameter("move_status_topic", "/gen3_torque_control/move_status")
        self.declare_parameter("abort_move_service", "/gen3_torque_control/abort_move")
        self.declare_parameter("check_collision_service", "/virtual_spring_node/check_collision_at")
        # Joint angles (rad, one per joint_names entry) of the robot's
        # "candle" pose -- arm straight up -- for ~/move_to_candle. Same
        # collision-checked path as move_to_study_start. Unset = no candle
        # move on this robot (the UI greys the button out).
        self.declare_parameter("candle_joint_angles", Parameter.Type.DOUBLE_ARRAY)
        # How long to wait for a move_status update confirming a move
        # actually started, NOT how long to wait for it to finish -- a real
        # move can take many seconds to tens of seconds, far longer than
        # rosbridge's own service-call timeout tolerates (see
        # _move_to_joint_angles). Completion is tracked by the UI's live
        # move-status display instead of this call's return.
        self.declare_parameter("move_confirm_timeout_sec", 3.0)
        self.declare_parameter("add_spring_service", "/virtual_spring_node/add_spring")
        self.declare_parameter("remove_spring_service", "/virtual_spring_node/remove_spring")
        self.declare_parameter("spring_node_get_parameters_service", "/virtual_spring_node/get_parameters")
        self.declare_parameter("safety_status_topic", "/virtual_spring_node/safety_status")
        # /kinova/joint_states_lowlevel, not plain /joint_states: this is
        # the topic name gen3_spring.launch.py already remaps
        # virtual_spring_node's subscription to, so gen3_torque_node must be
        # launched with a matching `-r joint_states:=...` remap for that
        # wiring to work at all (see the terminal-reminder text in
        # web/index.html) -- this node listens on the same remapped name so
        # its FK/interlock state matches what virtual_spring_node itself
        # sees, not gen3_torque_node's unremapped default.
        self.declare_parameter("joint_states_topic", "/kinova/joint_states_lowlevel")
        self.declare_parameter("joint_names", [
            "joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6", "joint_7",
        ])
        self.declare_parameter("urdf_path", "/home/katallen/sandbox/src/springcontroller/springcontroller/flat_urdf_files/gen3_kinova_flat.urdf")
        self.declare_parameter("locked_joint_names", [
            "robotiq_85_left_knuckle_joint",
            "robotiq_85_right_knuckle_joint",
            "robotiq_85_left_inner_knuckle_joint",
            "robotiq_85_right_inner_knuckle_joint",
            "robotiq_85_left_finger_tip_joint",
            "robotiq_85_right_finger_tip_joint",
        ])
        self.declare_parameter("prefer_robot_description", False)
        self.declare_parameter("robot_description_timeout_sec", 3.0)
        self.declare_parameter("tip_link_name", "end_effector_link")
        self.declare_parameter("reset_spring_name", "reset_tip_spring")
        self.declare_parameter("reset_spring_stiffness", 50.0)
        self.declare_parameter("reset_spring_damping", 5.0)
        self.declare_parameter("reset_spring_local_point", [0.0, 0.0, 0.1])
        # Prefix for virtual_spring_node's live per-spring retarget topic
        # (~/target/<name>) -- combined with reset_spring_name to retarget
        # the tip anchor spring in place (see _move_tip_spring_to_current)
        # without removing/recreating it, unlike reset_springs which does.
        self.declare_parameter("spring_target_topic_prefix", "/virtual_spring_node/target")
        self.declare_parameter("study_start_preset_path", "~/springcontroller_ui_study_start.yaml")
        # Workspace-calibration flow (preview_workspace_center /
        # finalize_study_conditions): seat_x/seat_y are the participant
        # midline's pre-set world-frame position (meters) -- a physical
        # constant of this setup, not derivable from anything else in the
        # repo, so it lives here as a param rather than hardcoded in
        # study_workspace_config.py. Update it if the seat mark ever moves.
        self.declare_parameter("workspace_seat_x", 0.0)
        self.declare_parameter("workspace_seat_y", 0.0)
        self.declare_parameter("workspace_study_data_dir", "~/gen3_study_data")
        self.declare_parameter("workspace_spring_name", "tip_spring")
        self.declare_parameter("workspace_spring_stiffness", 50.0)
        self.declare_parameter("workspace_spring_damping", 5.0)
        self.declare_parameter("workspace_pose_spring_name", "face_participant")
        # The 'block' link preset's held face points along its local +y,
        # not +z -- see LINK_PRESETS in web/index.html.
        # study_control_panel.yaml overrides this at launch; kept in sync
        # here as the fallback default.
        self.declare_parameter("workspace_pose_local_face_normal", [0.0, 1.0, 0.0])
        self.declare_parameter("workspace_pose_stiffness", 5.0)
        self.declare_parameter("workspace_pose_damping", 0.2)
        # Restoring pull (N/m) back toward position_center once the arm
        # drifts past position_radius -- see PoseSpring.position_stiffness
        # in virtual_spring.py. The "pose" condition has no separate
        # position-pulling spring of its own (see write_condition_yaml),
        # so without this the arm has nothing at all anchoring it once
        # past position_radius. An order of magnitude gentler than
        # workspace_spring_stiffness (50.0): meant as a soft "don't wander
        # off" bound, not a firm anchor.
        self.declare_parameter("workspace_pose_position_stiffness", 10.0)
        # Damping-only (stiffness 0) joint spring on joint_7, position
        # condition only -- tip_spring's attachment point sits on joint_7's
        # own rotation axis, so it has zero authority to arrest wrist-roll
        # drift there (see JointSpring's docstring in virtual_spring.py).
        # Damping-only so it resists drift velocity without pulling the
        # wrist back to a fixed angle if the participant/experimenter
        # rotates it on purpose. Not added to the pose condition: its
        # PoseSpring already drives joint_7 to aim local_face_normal at the
        # target, and a joint spring there would fight that correction.
        self.declare_parameter("workspace_joint7_spring_name", "joint7_damper")
        self.declare_parameter("workspace_joint7_name", "joint_7")
        self.declare_parameter("workspace_joint7_damping", 1.5)
        self.declare_parameter("joint_state_freshness_sec", 1.0)
        self.declare_parameter("safety_status_freshness_sec", 3.0)
        self.declare_parameter("service_call_timeout_sec", 5.0)

        gp = lambda name: self.get_parameter(name).value  # noqa: E731
        self._robot = gp("robot")
        self._robot_label = gp("robot_label")
        self._spring_launch_file = gp("spring_launch_file")
        self._torque_bridge_name = gp("torque_bridge_name")
        self._torque_backend = gp("torque_backend")
        if self._torque_backend not in ("bridge", "ros2_control"):
            raise ValueError(
                f"torque_backend must be 'bridge' or 'ros2_control', got '{self._torque_backend}'")
        self._controller_manager = gp("controller_manager").rstrip("/")
        self._effort_controller = gp("ros2_control_effort_controller")
        self._position_controller = gp("ros2_control_position_controller")
        self._gripper_command_service = gp("gripper_command_service")
        self._clear_faults_service = gp("clear_faults_service")
        self._gripper_activate_service = gp("gripper_activate_service")
        self._gripper_state_topic = gp("gripper_state_topic")
        self._gripper_requires_torque_off = bool(gp("gripper_requires_torque_off"))
        self._zero_torque_sensors_service = gp("zero_torque_sensors_service")
        self._meshcat_url = gp("meshcat_url")
        self._ui_link_presets = json.loads(gp("ui_link_presets") or "{}")
        self._ui_excluded_link_pattern = gp("ui_excluded_link_pattern")
        self._torque_enable_service = gp("torque_enable_service")
        self._torque_status_topic = gp("torque_status_topic")
        self._move_to_joint_angles_topic = gp("move_to_joint_angles_topic")
        self._move_status_topic = gp("move_status_topic")
        self._abort_move_service = gp("abort_move_service")
        self._check_collision_service = gp("check_collision_service")
        self._move_confirm_timeout_sec = float(gp("move_confirm_timeout_sec"))
        self._add_spring_service = gp("add_spring_service")
        self._remove_spring_service = gp("remove_spring_service")
        self._spring_node_get_parameters_service = gp("spring_node_get_parameters_service")
        self._safety_status_topic = gp("safety_status_topic")
        self._joint_states_topic = gp("joint_states_topic")
        self._joint_names = list(gp("joint_names"))
        # Declared with a type but no default (an empty DOUBLE_ARRAY default
        # can't be declared), so a config that doesn't set it -- Gen3, UR3e --
        # leaves it uninitialized: that means "no candle pose".
        try:
            candle = gp("candle_joint_angles")
        except ParameterUninitializedException:
            candle = None
        self._candle_joint_angles = [float(a) for a in candle] if candle else []
        if self._candle_joint_angles and len(self._candle_joint_angles) != len(self._joint_names):
            raise ValueError(
                f"candle_joint_angles has {len(self._candle_joint_angles)} entries but "
                f"joint_names has {len(self._joint_names)}")
        urdf_path = os.path.expanduser(gp("urdf_path"))
        # [""] stands in for "none" (a YAML [] can't be typed as a string array).
        locked_joint_names = [n for n in gp("locked_joint_names") if n]
        self._tip_link_name = gp("tip_link_name")
        self._reset_spring_name = gp("reset_spring_name")
        self._reset_spring_stiffness = float(gp("reset_spring_stiffness"))
        self._reset_spring_damping = float(gp("reset_spring_damping"))
        self._reset_spring_local_point = np.array(gp("reset_spring_local_point"), dtype=float)
        self._spring_target_topic_prefix = gp("spring_target_topic_prefix")
        self._study_start_preset_path = gp("study_start_preset_path")
        self._workspace_seat_x = float(gp("workspace_seat_x"))
        self._workspace_seat_y = float(gp("workspace_seat_y"))
        self._workspace_study_data_dir = gp("workspace_study_data_dir")
        self._workspace_spring_name = gp("workspace_spring_name")
        self._workspace_spring_stiffness = float(gp("workspace_spring_stiffness"))
        self._workspace_spring_damping = float(gp("workspace_spring_damping"))
        self._workspace_pose_spring_name = gp("workspace_pose_spring_name")
        self._workspace_pose_local_face_normal = list(gp("workspace_pose_local_face_normal"))
        self._workspace_pose_stiffness = float(gp("workspace_pose_stiffness"))
        self._workspace_pose_damping = float(gp("workspace_pose_damping"))
        self._workspace_pose_position_stiffness = float(gp("workspace_pose_position_stiffness"))
        self._workspace_joint7_spring_name = gp("workspace_joint7_spring_name")
        self._workspace_joint7_name = gp("workspace_joint7_name")
        self._workspace_joint7_damping = float(gp("workspace_joint7_damping"))
        self._joint_state_freshness_sec = float(gp("joint_state_freshness_sec"))
        self._safety_status_freshness_sec = float(gp("safety_status_freshness_sec"))
        self._service_call_timeout_sec = float(gp("service_call_timeout_sec"))

        # ------------------------------------------------------------
        # FK model (kinematics only -- no SRDF/collision needed here)
        # ------------------------------------------------------------
        # Same source preference as virtual_spring_node: /robot_description
        # if something publishes it, else urdf_path. FK here must use the
        # same model the springs do, or "use current position" targets land
        # off by any frame offset between the two (e.g. the UR cell's cart).
        urdf_xml = (
            fetch_robot_description(self, float(gp("robot_description_timeout_sec")))
            if gp("prefer_robot_description") else None
        )
        if urdf_xml is not None:
            self.get_logger().info("FK model loaded from /robot_description.")
            self._arm = URDFArmConfiguration.from_xml_string(
                urdf_xml, srdf_path="", locked_joint_names=locked_joint_names,
            )
        else:
            self._arm = URDFArmConfiguration.from_urdf(
                urdf_path, srdf_path="", locked_joint_names=locked_joint_names,
            )
        self._joint_order: Optional[list[int]] = None  # built on first /joint_states msg

        # ------------------------------------------------------------
        # Cached live state
        # ------------------------------------------------------------
        self._joint_state_freshness = _Freshness()
        self._torque_status_freshness = _Freshness()
        self._safety_status_freshness = _Freshness()
        self._move_status_freshness = _Freshness()

        cb_group = ReentrantCallbackGroup()

        self.create_subscription(
            JointState, self._joint_states_topic, self._joint_state_cb, 10,
            callback_group=cb_group,
        )
        if self._torque_backend == "bridge" and self._torque_status_topic:
            self.create_subscription(
                String, self._torque_status_topic, self._torque_status_cb, 10,
                callback_group=cb_group,
            )
        self.create_subscription(
            String, self._safety_status_topic, self._safety_status_cb, 10,
            callback_group=cb_group,
        )
        if self._move_status_topic:
            self.create_subscription(
                String, self._move_status_topic, self._move_status_cb, 10,
                callback_group=cb_group,
            )

        # TRANSIENT_LOCAL: matches virtual_spring_node's own QoS for this
        # topic (see its target_qos) -- current target is state, not a
        # stream, and every publisher on ~/target/<name> needs matching
        # durability or DDS refuses to deliver between them (a plain
        # default-QoS publisher here triggers a "requesting incompatible
        # QoS ... DURABILITY" warning).
        latched_qos = QoSProfile(
            depth=1,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE,
        )

        # ------------------------------------------------------------
        # Clients to other nodes' services/actions
        # ------------------------------------------------------------
        self._torque_enable_client = None
        self._switch_controller_client = None
        self._list_controllers_client = None
        if self._torque_backend == "bridge" and self._torque_enable_service:
            self._torque_enable_client = self.create_client(
                SetBool, self._torque_enable_service, callback_group=cb_group)
        if self._torque_backend == "ros2_control":
            self._switch_controller_client = self.create_client(
                SwitchController, f"{self._controller_manager}/switch_controller",
                callback_group=cb_group)
            self._list_controllers_client = self.create_client(
                ListControllers, f"{self._controller_manager}/list_controllers",
                callback_group=cb_group)
        self._abort_move_client = None
        if self._abort_move_service:
            self._abort_move_client = self.create_client(
                Trigger, self._abort_move_service, callback_group=cb_group)
        self._check_collision_client = self.create_client(
            CheckCollisionAtAngles, self._check_collision_service, callback_group=cb_group)
        self._add_spring_client = self.create_client(
            AddSpring, self._add_spring_service, callback_group=cb_group)
        self._remove_spring_client = self.create_client(
            RemoveSpring, self._remove_spring_service, callback_group=cb_group)
        self._spring_params_client = self.create_client(
            GetParameters, self._spring_node_get_parameters_service, callback_group=cb_group)
        self._move_command_pub = None
        if self._move_to_joint_angles_topic:
            self._move_command_pub = self.create_publisher(
                Float64MultiArray, self._move_to_joint_angles_topic, 10)
        # ros2_control moves: the status the bridges publish themselves is
        # produced here instead, and republished on ~/move_status.
        self._trajectory_mover: Optional[TrajectoryMover] = None
        self._move_status_pub = None
        trajectory_action = gp("ros2_control_trajectory_action")
        if self._torque_backend == "ros2_control" and trajectory_action:
            self._move_status_pub = self.create_publisher(String, "~/move_status", 10)
            self._trajectory_mover = TrajectoryMover(
                self, cb_group,
                action_name=trajectory_action,
                max_joint_vel=float(gp("move_max_joint_vel")),
                min_duration_sec=float(gp("min_move_duration_sec")),
                current_joint_state=self._current_joint_state,
                set_move_status=self._set_move_status,
                wait_for_future=self._wait_for_future,
            )
        self._tip_spring_target_pub = self.create_publisher(
            PointStamped, f"{self._spring_target_topic_prefix}/{self._reset_spring_name}", latched_qos)

        # ------------------------------------------------------------
        # Publisher: ~/study_start_status (latched -- late subscribers still
        # see the current defined/not-defined state without waiting for the
        # next capture).
        # ------------------------------------------------------------
        self._study_start_status_pub = self.create_publisher(
            String, "~/study_start_status", latched_qos)
        self._publish_study_start_status()

        # ~/robot_profile (latched JSON): everything the UI needs to wire
        # itself to this robot -- topic/service names, joint names, which
        # controls exist -- so web/index.html carries no robot-specific names.
        self._robot_profile_pub = self.create_publisher(
            String, "~/robot_profile", latched_qos)
        self._robot_profile_pub.publish(String(data=json.dumps(self._robot_profile())))

        # ros2_control backend only: list_controllers polled into the same
        # ENABLED/DISABLED vocabulary the Kinova bridges publish, so the UI
        # and _require_torque_disabled treat every robot alike.
        self._torque_status_pub = None
        if self._torque_backend == "ros2_control":
            self._torque_status_pub = self.create_publisher(String, "~/torque_status", 10)
            self._list_controllers_pending = False
            self.create_timer(
                float(gp("ros2_control_poll_sec")), self._poll_controllers,
                callback_group=cb_group)

        # ------------------------------------------------------------
        # Services this node exposes
        # ------------------------------------------------------------
        self.create_service(Trigger, "~/enable_position_control",
                             self._enable_position_control_cb, callback_group=cb_group)
        self.create_service(EnableTorqueControl, "~/enable_torque_control",
                             self._enable_torque_control_cb, callback_group=cb_group)
        self.create_service(Trigger, "~/soft_estop",
                             self._soft_estop_cb, callback_group=cb_group)
        self.create_service(Trigger, "~/move_to_study_start",
                             self._move_to_study_start_cb, callback_group=cb_group)
        self.create_service(Trigger, "~/move_to_candle",
                            self._move_to_candle_cb, callback_group=cb_group)
        self.create_service(MoveToJointAngles, "~/move_to_joint_angles",
                             self._move_to_joint_angles_cb, callback_group=cb_group)
        self.create_service(Trigger, "~/set_current_as_study_start",
                             self._set_current_as_study_start_cb, callback_group=cb_group)
        self.create_service(Trigger, "~/reset_springs",
                             self._reset_springs_cb, callback_group=cb_group)
        self.create_service(GetLinkPose, "~/get_link_pose",
                             self._get_link_pose_cb, callback_group=cb_group)
        self.create_service(ListLinkNames, "~/list_link_names",
                             self._list_link_names_cb, callback_group=cb_group)
        self.create_service(PreviewWorkspaceCenter, "~/preview_workspace_center",
                             self._preview_workspace_center_cb, callback_group=cb_group)
        self.create_service(FinalizeStudyConditions, "~/finalize_study_conditions",
                             self._finalize_study_conditions_cb, callback_group=cb_group)
        self.create_service(AssignConditionOrder, "~/assign_condition_order",
                             self._assign_condition_order_cb, callback_group=cb_group)
        self.create_service(LogEvent, "~/log_event",
                             self._log_event_cb, callback_group=cb_group)

        self.get_logger().info("study_control_panel_node ready.")

    # ------------------------------------------------------------
    # Small helpers
    # ------------------------------------------------------------

    def _now(self) -> float:
        return self.get_clock().now().nanoseconds / 1e9

    def _wait_for_future(self, future, timeout_sec: float):
        """Busy-wait for an rclpy Future without spinning this node
        ourselves -- safe under a MultiThreadedExecutor because other
        executor threads keep servicing the callbacks that will complete
        this future while the current thread just sleeps and polls."""
        start = time.monotonic()
        while not future.done():
            if time.monotonic() - start > timeout_sec:
                return None
            time.sleep(0.005)
        try:
            return future.result()
        except Exception:
            return None

    def _call_sync(self, client, request, timeout_sec: Optional[float] = None):
        """Call a service and block (see _wait_for_future) until it
        completes or times out. Returns None on unavailable/timeout/error --
        callers turn that into an 'is X running?' message."""
        timeout_sec = self._service_call_timeout_sec if timeout_sec is None else timeout_sec
        if not client.wait_for_service(timeout_sec=1.0):
            return None
        future = client.call_async(request)
        return self._wait_for_future(future, timeout_sec)

    # ------------------------------------------------------------
    # Subscription callbacks
    # ------------------------------------------------------------

    def _joint_state_cb(self, msg: JointState) -> None:
        now = self._now()
        self._joint_state_freshness.update(msg, now)

        if self._joint_order is None:
            pinocchio_names = self._arm.joint_names
            ros_names = list(msg.name)
            order, missing = resolve_joint_indices(ros_names, pinocchio_names)
            if missing:
                self.get_logger().error(
                    f"Joint name mismatch between {self._joint_states_topic} and "
                    f"the URDF: {missing} not found. ROS names: {ros_names}, "
                    f"URDF names: {pinocchio_names}",
                    throttle_duration_sec=10.0,
                )
                return
            self._joint_order = order

        if len(msg.position) != len(msg.name) or max(self._joint_order) >= len(msg.position):
            return
        pos = np.array(msg.position)
        vel = np.array(msg.velocity) if msg.velocity else np.zeros(len(msg.position))
        self._arm.update_from_angles(pos[self._joint_order], vel[self._joint_order])

    def _torque_status_cb(self, msg: String) -> None:
        self._torque_status_freshness.update(msg.data, self._now())

    def _safety_status_cb(self, msg: String) -> None:
        self._safety_status_freshness.update(msg.data, self._now())

    def _move_status_cb(self, msg: String) -> None:
        self._move_status_freshness.update(msg.data, self._now())

    def _set_move_status(self, value: str) -> None:
        """TrajectoryMover's status callback: cache it like a bridge's
        move_status and republish it for the UI."""
        self._move_status_freshness.update(value, self._now())
        self._move_status_pub.publish(String(data=value))

    def _current_joint_state(self) -> Optional[tuple[list[str], list[float]]]:
        """(names as the driver publishes them, positions), in joint_names
        order, from a fresh joint state; None if stale or a joint is missing."""
        if not self._joint_state_freshness.is_fresh(self._now(), self._joint_state_freshness_sec):
            return None
        msg: JointState = self._joint_state_freshness.value
        indices, missing = resolve_joint_indices(list(msg.name), self._joint_names)
        if missing or max(indices) >= len(msg.position):
            return None
        return [msg.name[i] for i in indices], [float(msg.position[i]) for i in indices]

    # ------------------------------------------------------------
    # Robot profile + ros2_control torque status
    # ------------------------------------------------------------

    def _robot_profile(self) -> dict:
        ros2_control = self._torque_backend == "ros2_control"
        torque_status_topic = (
            f"{self.get_fully_qualified_name()}/torque_status" if ros2_control
            else self._torque_status_topic
        )
        has_torque = ros2_control or bool(self._torque_enable_service)
        trajectory_moves = self._trajectory_mover is not None
        move_status_topic = (
            f"{self.get_fully_qualified_name()}/move_status" if trajectory_moves
            else self._move_status_topic
        )
        return {
            "robot": self._robot,
            "robot_label": self._robot_label,
            "spring_launch_file": self._spring_launch_file,
            "torque_bridge_name": self._torque_bridge_name,
            "torque_backend": self._torque_backend,
            "torque_status_topic": torque_status_topic,
            "move_status_topic": move_status_topic,
            "joint_states_topic": self._joint_states_topic,
            "joint_names": self._joint_names,
            "gripper_command_service": self._gripper_command_service,
            "gripper_activate_service": self._gripper_activate_service,
            "gripper_state_topic": self._gripper_state_topic,
            "clear_faults_service": self._clear_faults_service,
            "zero_torque_sensors_service": self._zero_torque_sensors_service,
            "meshcat_url": self._meshcat_url,
            "link_presets": self._ui_link_presets,
            "excluded_link_pattern": self._ui_excluded_link_pattern,
            "study_data_dir": self._workspace_study_data_dir,
            "features": {
                "torque": has_torque,
                "move": trajectory_moves or bool(
                    self._move_to_joint_angles_topic and self._move_status_topic),
                "abort_move": trajectory_moves or bool(self._abort_move_service),
                "gripper": bool(self._gripper_command_service),
                "gripper_requires_torque_off": self._gripper_requires_torque_off,
                "clear_faults": bool(self._clear_faults_service),
                "candle": bool(self._candle_joint_angles),
                "zero_torque_sensors": bool(self._zero_torque_sensors_service),
            },
        }

    def _poll_controllers(self) -> None:
        """Timer callback (ros2_control backend). Asynchronous on purpose:
        a blocking _call_sync here would park an executor thread every tick
        whenever controller_manager is down."""
        if self._list_controllers_pending or not self._list_controllers_client.service_is_ready():
            return
        self._list_controllers_pending = True
        future = self._list_controllers_client.call_async(ListControllers.Request())
        future.add_done_callback(self._on_list_controllers)

    def _on_list_controllers(self, future) -> None:
        self._list_controllers_pending = False
        try:
            resp = future.result()
        except Exception:
            return
        states = {c.name: c.state for c in resp.controller}
        status = "ENABLED" if states.get(self._effort_controller) == "active" else "DISABLED"
        self._torque_status_freshness.update(status, self._now())
        self._torque_status_pub.publish(String(data=status))

    # ------------------------------------------------------------
    # Publish helper
    # ------------------------------------------------------------

    def _publish_study_start_status(self) -> None:
        preset = load_preset(self._study_start_preset_path)
        payload = {
            "defined": preset is not None,
            "joint_angles": preset["joint_angles"] if preset else None,
            "path": self._study_start_preset_path,
            "n_joints": len(self._joint_names),
        }
        self._study_start_status_pub.publish(String(data=json.dumps(payload)))

    # ------------------------------------------------------------
    # Shared low-level actions used by the interlocked services
    # ------------------------------------------------------------

    def _set_torque(self, data: bool) -> tuple[bool, str]:
        if self._torque_backend == "ros2_control":
            return self._switch_controllers(data)
        if self._torque_enable_client is None:
            return False, f"The {self._robot_label} has no torque on/off control configured."
        req = SetBool.Request()
        req.data = data
        resp = self._call_sync(self._torque_enable_client, req)
        if resp is None:
            return False, (
                f"{self._torque_enable_service} unavailable -- is "
                f"{self._torque_bridge_name} running?"
            )
        return resp.success, resp.message

    def _switch_controllers(self, torque_on: bool) -> tuple[bool, str]:
        """Torque on: effort controller in, position controller out
        (STRICT, so a failure leaves both as they were). Off: the reverse."""
        effort, position = self._effort_controller, self._position_controller
        unavailable = (
            f"{self._controller_manager}/switch_controller unavailable -- is "
            f"the {self._robot_label} driver running?"
        )
        list_resp = self._call_sync(self._list_controllers_client, ListControllers.Request())
        if list_resp is None:
            return False, unavailable
        states = {c.name: c.state for c in list_resp.controller}
        for name in (effort, position):
            if name not in states:
                return False, f"Controller '{name}' is not loaded in {self._controller_manager}."

        on, off = (effort, position) if torque_on else (position, effort)
        status = "ENABLED" if torque_on else "DISABLED"
        req = SwitchController.Request()
        # Only list what actually has to change: a STRICT switch refuses to
        # activate an already-active controller (or deactivate an inactive
        # one), which would make a second "torque off" -- e.g. the soft
        # e-stop with torque already off -- fail.
        req.activate_controllers = [on] if states[on] != "active" else []
        req.deactivate_controllers = [off] if states[off] == "active" else []
        if not req.activate_controllers and not req.deactivate_controllers:
            self._torque_status_freshness.update(status, self._now())
            self._torque_status_pub.publish(String(data=status))
            return True, f"Torque control already {'enabled' if torque_on else 'disabled'} ({on} active)."
        req.strictness = SwitchController.Request.STRICT
        req.activate_asap = True
        req.timeout.sec = 3  # the default 0 waits forever on a stuck controller
        resp = self._call_sync(self._switch_controller_client, req)
        if resp is None:
            return False, unavailable
        if not resp.ok:
            message = getattr(resp, "message", "") or "see the controller_manager log"
            return False, (
                f"switch_controller refused activating {req.activate_controllers} / "
                f"deactivating {req.deactivate_controllers}: {message}"
            )
        # Reflect the switch now rather than up to one poll period later,
        # so _require_torque_disabled and the UI badge don't lag it.
        self._torque_status_freshness.update(status, self._now())
        self._torque_status_pub.publish(String(data=status))
        return True, f"Torque control {'enabled' if torque_on else 'disabled'} ({on} active)."

    def _abort_move(self) -> tuple[bool, str]:
        if self._trajectory_mover is not None:
            return self._trajectory_mover.abort_move()
        if self._abort_move_client is None:
            return True, "no move to abort on this robot"
        resp = self._call_sync(self._abort_move_client, Trigger.Request(), timeout_sec=2.0)
        if resp is None:
            return False, (
                f"{self._abort_move_service} unavailable -- is "
                f"{self._torque_bridge_name} running?"
            )
        return resp.success, resp.message

    def _move_to_joint_angles(self, angles: list[float]) -> tuple[bool, str]:
        """
        Collision-checked move via gen3_torque_control's
        move_to_joint_angles topic -- mirrors test/move_to_joint_angles.py's
        logic (this node is itself a ROS client of both services, not a
        subprocess wrapper around that script). Refuses (no move published)
        if the target is in outright collision, or if the collision check
        itself is unreachable (fails closed); warns but proceeds if only in
        the danger zone.

        Only waits for confirmation the move *started*, not for it to
        finish -- a real PlayJointTrajectory move can take many seconds to
        tens of seconds, far longer than rosbridge's own service-call
        timeout tolerates. Actual completion is tracked separately by the
        UI's live move-status display (gen3_torque_control/move_status),
        not this call's return.
        """
        if self._move_command_pub is None and self._trajectory_mover is None:
            return False, (
                f"The {self._robot_label} has no move-to-joint-angles interface "
                "configured in this panel."
            )
        check_resp = self._call_sync(
            self._check_collision_client,
            CheckCollisionAtAngles.Request(joint_angles_rad=angles),
            timeout_sec=5.0,
        )
        if check_resp is None:
            return False, (
                f"{self._check_collision_service} unavailable -- is "
                "virtual_spring_node running? NOT moving (fail closed)."
            )
        if check_resp.in_collision:
            return False, (
                f"Target would be in collision (closest pair: {check_resp.link_a}, "
                f"{check_resp.link_b}, min_distance={check_resp.min_distance:.4f}m). NOT moving."
            )
        danger_note = ""
        if check_resp.in_danger:
            danger_note = (
                f" (in danger zone, min_distance={check_resp.min_distance:.4f}m, "
                f"closest pair: {check_resp.link_a}, {check_resp.link_b} -- "
                "proceeding, not outright collision)"
            )

        issue_time = self._now()
        if self._trajectory_mover is not None:
            err = self._trajectory_mover.start_move([float(a) for a in angles])
            if err is not None:
                return False, f"{err} NOT moving.{danger_note}"
        else:
            self._move_command_pub.publish(Float64MultiArray(data=[float(a) for a in angles]))

        # Busy-wait only for a move_status update newer than issue_time --
        # any status at all, "MOVING" included, just confirms
        # gen3_torque_node (or the trajectory controller) actually received
        # and started the command. Bounded by move_confirm_timeout_sec (a
        # few seconds), not the move's own duration.
        deadline = time.monotonic() + self._move_confirm_timeout_sec
        while time.monotonic() < deadline:
            stamp = self._move_status_freshness.stamp()
            if stamp is not None and stamp >= issue_time:
                break
            time.sleep(0.02)
        else:
            return False, (
                f"No move status update after sending the move -- is "
                f"{self._torque_bridge_name} running?{danger_note}"
            )

        status = self._move_status_freshness.value
        if status == "MOVING":
            return True, f"Move started -- watch 'move status' for completion.{danger_note}"
        if status == "SUCCEEDED":
            return True, f"Move completed.{danger_note}"
        return False, f"Move did not start: status '{status}'.{danger_note}"

    def _list_current_spring_names(self) -> Optional[list[str]]:
        """Live query of virtual_spring_node's spring_names/
        pose_spring_names/joint_spring_names parameters (not a
        cached topic value -- ~/springs_updated is only published on
        add/remove, so a cache could easily be stale/empty just because
        this node started after the last change). Returns None if the
        parameter service is unavailable (virtual_spring_node not
        running). Must query all three lists -- _reset_springs_cb relies
        on this to remove every spring, pose springs included, not just
        position ones."""
        req = GetParameters.Request()
        req.names = ["spring_names", "pose_spring_names", "joint_spring_names"]
        resp = self._call_sync(self._spring_params_client, req, timeout_sec=2.0)
        if resp is None:
            return None
        names: list[str] = []
        for value in resp.values:
            if value.type == ParameterType.PARAMETER_STRING_ARRAY:
                names.extend(n for n in value.string_array_value if n)
        return names

    # ------------------------------------------------------------
    # Interlocked services
    # ------------------------------------------------------------

    def _enable_position_control_cb(self, request, response):
        """
        "Position control" no longer means a separate ros2_control
        controller (see move_to_joint_angles_topic's declare_parameter
        comment) -- disabling torque already leaves the arm holding
        position via SINGLE_LEVEL_SERVOING, and that's the only state
        move_to_joint_angles/move_to_study_start can run from. Kept as its
        own named service (rather than folding into the frontend's
        disableTorque path) since it's the interlocked, UI-facing entry
        point for "make it safe to jog/move the arm."
        """
        ok, msg = self._set_torque(False)
        response.success = ok
        response.message = msg if ok else f"Torque disable failed: {msg}."
        return response

    def _enable_torque_control_cb(self, request, response):
        now = self._now()
        if not self._safety_status_freshness.is_fresh(now, self._safety_status_freshness_sec):
            response.success = False
            response.message = (
                f"No recent {self._safety_status_topic} -- is virtual_spring_node running?"
            )
            return response

        status = self._safety_status_freshness.value or ""
        if not status.startswith("SAFE") and not request.allow_danger:
            response.success = False
            response.message = (
                f"safety_status reports '{status}' -- refusing to enable torque "
                "control (check 'Override safety interlock' to override)."
            )
            return response

        ok, msg = self._set_torque(True)
        if not ok:
            response.success = False
            response.message = f"Torque enable failed: {msg}."
            return response

        response.success = True
        response.message = "Torque control enabled."
        return response

    def _soft_estop_cb(self, request, response):
        # Abort first: an in-flight move_to_joint_angles holds
        # gen3_torque_control's _kortex_lock for its whole duration
        # (deliberately, so torque-enable can't race in mid-move -- see
        # move_to_joint_angles/kinova_torque_control_node), so _set_torque
        # below would otherwise queue up behind it for as long as that
        # node's own move_timeout_sec (default 30s) instead of taking
        # effect immediately.
        abort_ok, abort_msg = self._abort_move()
        torque_ok, torque_msg = self._set_torque(False)

        response.success = torque_ok and abort_ok
        response.message = (
            f"Abort move: {'ok' if abort_ok else 'FAILED - ' + abort_msg}. "
            f"Torque control: {'disabled' if torque_ok else 'FAILED - ' + torque_msg}."
        )
        return response

    # ------------------------------------------------------------
    # Study-start preset
    # ------------------------------------------------------------

    def _require_torque_disabled(self) -> Optional[str]:
        """Returns an error message if torque control isn't confirmed off,
        or None if it's safe to proceed (used by every move-issuing
        service)."""
        now = self._now()
        if not self._torque_status_freshness.is_fresh(now, self._joint_state_freshness_sec):
            return (
                "No recent torque status -- cannot confirm torque "
                f"control is off. Is {self._torque_bridge_name} running?"
            )
        if self._torque_status_freshness.value == "ENABLED":
            return "Torque control is enabled. Turn it off before moving."
        return None

    def _move_to_study_start_cb(self, request, response):
        preset = load_preset(self._study_start_preset_path)
        if preset is None:
            response.success = False
            response.message = (
                "No study-start preset saved yet. Jog the arm to the desired "
                "pose, then use 'Set current position as study start'."
            )
            return response

        err = self._require_torque_disabled()
        if err is not None:
            response.success = False
            response.message = err
            return response

        by_name = dict(zip(preset["joint_names"], preset["joint_angles"]))
        missing = [n for n in self._joint_names if n not in by_name]
        if missing:
            response.success = False
            response.message = f"Study-start preset is missing joints: {missing}"
            return response
        angles = [float(by_name[n]) for n in self._joint_names]

        response.success, response.message = self._move_to_joint_angles(angles)
        return response

    def _move_to_candle_cb(self, request, response):
        if not self._candle_joint_angles:
            response.success = False
            response.message = f"No candle pose configured for the {self._robot_label}."
            return response

        err = self._require_torque_disabled()
        if err is not None:
            response.success = False
            response.message = err
            return response

        response.success, response.message = self._move_to_joint_angles(list(self._candle_joint_angles))
        return response

    def _move_to_joint_angles_cb(self, request, response):
        angles = list(request.joint_angles_rad)
        if len(angles) != len(self._joint_names):
            response.success = False
            response.message = (
                f"Expected {len(self._joint_names)} joint_angles_rad, got {len(angles)}."
            )
            return response

        err = self._require_torque_disabled()
        if err is not None:
            response.success = False
            response.message = err
            return response

        response.success, response.message = self._move_to_joint_angles([float(a) for a in angles])
        return response

    def _set_current_as_study_start_cb(self, request, response):
        now = self._now()
        if not self._joint_state_freshness.is_fresh(now, self._joint_state_freshness_sec):
            response.success = False
            response.message = f"No recent {self._joint_states_topic} -- is {self._torque_bridge_name} running?"
            return response

        msg: JointState = self._joint_state_freshness.value
        indices, missing = resolve_joint_indices(list(msg.name), self._joint_names)
        if missing:
            response.success = False
            response.message = f"Missing joints in {self._joint_states_topic}: {missing}"
            return response

        angles = [msg.position[i] for i in indices]
        save_preset(self._study_start_preset_path, self._joint_names, angles)
        self._publish_study_start_status()

        # Also move the tip spring here -- otherwise it's left targeting
        # wherever it was before, and the next torque-enable immediately
        # pulls the arm away from the study-start pose just captured.
        spring_note = self._move_tip_spring_to_current()

        response.success = True
        response.message = f"Saved current pose as study start ({len(angles)} joints). {spring_note}"
        return response

    # ------------------------------------------------------------
    # Tip spring retargeting (shared by set_current_as_study_start and
    # reset_springs -- the former retargets in place, the latter removes
    # every spring first, but both want the same "anchor at the current tip
    # position" point)
    # ------------------------------------------------------------

    def _current_tip_world_point(self) -> np.ndarray:
        self._arm.validate_link_name(self._tip_link_name)
        T = self._arm.get_link_transform(self._tip_link_name)
        return T[:3, :3] @ self._reset_spring_local_point + T[:3, 3]

    def _move_tip_spring_to_current(self) -> str:
        """
        Ensure self._reset_spring_name exists and is targeted at the
        current tip position -- retargets in place via
        ~/target/<name> (spring_target_topic_prefix) if it already exists,
        otherwise creates it fresh via AddSpring (same params
        reset_springs uses). Returns a short status string for the caller
        to fold into its own response message; never raises.
        """
        try:
            world_point = self._current_tip_world_point()
        except Exception as e:
            return f"Could not move tip spring: FK for '{self._tip_link_name}' failed: {e}."

        names = self._list_current_spring_names()
        if names is None:
            return (
                f"Could not move tip spring: {self._spring_node_get_parameters_service} "
                "unavailable -- is virtual_spring_node running?"
            )

        if self._reset_spring_name in names:
            msg = PointStamped()
            msg.header.frame_id = "world"
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.point.x, msg.point.y, msg.point.z = [float(v) for v in world_point]
            self._tip_spring_target_pub.publish(msg)
            return f"Tip spring '{self._reset_spring_name}' retargeted to current position."

        add_req = AddSpring.Request()
        add_req.name = self._reset_spring_name
        add_req.link_name = self._tip_link_name
        add_req.stiffness = self._reset_spring_stiffness
        add_req.damping = self._reset_spring_damping
        add_req.rest_length = 0.0
        add_req.local_point = [float(v) for v in self._reset_spring_local_point]
        add_req.target = [float(v) for v in world_point]
        add_req.inner_radius = 0.0
        add_req.outer_radius = 0.0
        add_resp = self._call_sync(self._add_spring_client, add_req)
        if add_resp is None:
            return f"Could not move tip spring: {self._add_spring_service} unavailable/timed out."
        if not add_resp.success:
            return f"Could not move tip spring: {add_resp.message}"
        return f"Tip spring '{self._reset_spring_name}' created at current position."

    # ------------------------------------------------------------
    # Reset springs
    # ------------------------------------------------------------

    def _reset_springs_cb(self, request, response):
        now = self._now()
        if not self._joint_state_freshness.is_fresh(now, self._joint_state_freshness_sec):
            response.success = False
            response.message = (
                f"No recent {self._joint_states_topic} -- cannot compute current "
                "tip position. Springs left unchanged."
            )
            return response

        names = self._list_current_spring_names()
        if names is None:
            response.success = False
            response.message = (
                f"{self._spring_node_get_parameters_service} unavailable -- is "
                f"{self._spring_launch_file} (virtual_spring_node) running?"
            )
            return response

        removal_failures = []
        for name in names:
            req = RemoveSpring.Request()
            req.name = name
            resp = self._call_sync(self._remove_spring_client, req)
            if resp is None:
                removal_failures.append(f"{name} (service call failed/timed out)")
            elif not resp.success:
                removal_failures.append(f"{name} ({resp.message})")

        try:
            world_point = self._current_tip_world_point()
        except Exception as e:
            response.success = False
            response.message = (
                f"Removed {len(names) - len(removal_failures)}/{len(names)} spring(s), "
                f"but FK for tip link '{self._tip_link_name}' failed: {e}. "
                "No anchor spring re-added."
            )
            return response

        add_req = AddSpring.Request()
        add_req.name = self._reset_spring_name
        add_req.link_name = self._tip_link_name
        add_req.stiffness = self._reset_spring_stiffness
        add_req.damping = self._reset_spring_damping
        add_req.rest_length = 0.0
        add_req.local_point = [float(v) for v in self._reset_spring_local_point]
        add_req.target = [float(v) for v in world_point]
        add_req.inner_radius = 0.0
        add_req.outer_radius = 0.0
        add_resp = self._call_sync(self._add_spring_client, add_req)

        parts = []
        if removal_failures:
            parts.append(f"Failed to remove: {removal_failures}.")
        else:
            parts.append(f"Removed {len(names)} existing spring(s).")

        if add_resp is None:
            parts.append(f"{self._add_spring_service} unavailable/timed out -- anchor spring NOT added.")
            response.success = False
        else:
            parts.append(
                f"Anchor spring '{self._reset_spring_name}': "
                f"{'added' if add_resp.success else 'FAILED - ' + add_resp.message}."
            )
            response.success = add_resp.success and not removal_failures

        response.message = " ".join(parts)
        return response

    # ------------------------------------------------------------
    # FK helpers for the spring panel
    # ------------------------------------------------------------

    def _get_link_pose_cb(self, request, response):
        now = self._now()
        if not self._joint_state_freshness.is_fresh(now, self._joint_state_freshness_sec):
            response.success = False
            response.message = f"No recent {self._joint_states_topic} -- is {self._torque_bridge_name} running?"
            response.point = [0.0, 0.0, 0.0]
            return response

        try:
            self._arm.validate_link_name(request.link_name)
        except ValueError as e:
            response.success = False
            response.message = str(e)
            response.point = [0.0, 0.0, 0.0]
            return response

        T = self._arm.get_link_transform(request.link_name)
        local_point = np.array(request.local_point, dtype=float)
        response.success = True
        response.message = "ok"
        response.point = [float(v) for v in (T[:3, :3] @ local_point + T[:3, 3])]
        return response

    def _list_link_names_cb(self, request, response):
        # Excludes joint frames (pinocchio auto-creates one per URDF joint,
        # same name as the joint e.g. "joint_1") -- anchoring a spring to a
        # joint frame (not a real rigid body) causes seriously unstable
        # behavior, so it's still a valid link_name for
        # validate_link_name/get_link_pose, just not offered in this
        # picker.
        response.success = True
        response.message = "ok"
        joint_names = set(self._arm.joint_names)
        response.link_names = sorted(n for n in self._arm.link_names if n not in joint_names)
        return response

    # ------------------------------------------------------------
    # Workspace calibration (participant measurements -> study condition
    # YAML files). See study_workspace_config.py for the underlying
    # geometry/YAML-writing logic -- these two handlers just adapt it to
    # ROS request/response messages.
    # ------------------------------------------------------------

    def _preview_workspace_center_cb(self, request, response):
        center = compute_candidate_center(
            self._workspace_seat_x, self._workspace_seat_y,
            request.eye_height_cm, request.arm_length_cm,
        )
        eye_location = compute_eye_location(
            self._workspace_seat_x, self._workspace_seat_y, request.eye_height_cm,
        )
        response.success = True
        response.message = "ok"
        response.center = [float(center["x"]), float(center["y"]), float(center["z"])]
        response.center_math = describe_candidate_center(
            self._workspace_seat_x, self._workspace_seat_y, request.arm_length_cm, center,
        )
        response.eye_location = [
            float(eye_location["x"]), float(eye_location["y"]), float(eye_location["z"]),
        ]
        response.orientation_local_face_normal = [
            float(v) for v in self._workspace_pose_local_face_normal
        ]
        return response

    def _finalize_study_conditions_cb(self, request, response):
        id_error = validate_participant_id(request.participant_id)
        if id_error:
            response.success = False
            response.message = id_error
            response.already_exists = False
            response.position_path = ""
            response.pose_path = ""
            response.kt_path = ""
            response.warnings = []
            return response

        # Existence check happens before any of the (comparatively
        # expensive) geometry/YAML-content computation below, and before
        # touching disk at all -- request.overwrite=False (the UI's
        # default first attempt) refuses outright rather than silently
        # clobbering a previous participant run with the same ID, since
        # position.yaml/pose.yaml/KT.yaml are exactly what gen3_spring.
        # launch.py reads condition parameters from. The UI is expected to
        # re-call with overwrite=True (an explicit "Overwrite participant"
        # click) or a different participant_id (an explicit "Save with new
        # participant ID" click) in response.
        data_dir = os.path.expanduser(request.data_dir or self._workspace_study_data_dir)
        participant_dir = os.path.join(data_dir, request.participant_id)
        position_path = os.path.join(participant_dir, "position.yaml")
        pose_path = os.path.join(participant_dir, "pose.yaml")
        kt_path = os.path.join(participant_dir, "KT.yaml")
        existing = [p for p in (position_path, pose_path, kt_path) if os.path.isfile(p)]
        if existing and not request.overwrite:
            response.success = False
            response.message = (
                f"Participant '{request.participant_id}' already has saved condition "
                f"file(s): {', '.join(existing)}. Overwrite, or save with a new "
                f"participant ID."
            )
            response.already_exists = True
            response.position_path = ""
            response.pose_path = ""
            response.kt_path = ""
            response.warnings = []
            return response

        center = {
            "x": float(request.target[0]),
            "y": float(request.target[1]),
            "z": float(request.target[2]),
        }
        condition_params = compute_condition_params(
            center, request.eye_height_cm, request.arm_length_cm, request.ramp_margin_cm,
        )
        # In front of the participant's actual face (chair position), NOT
        # above the approved reach-center -- those are two different
        # points on the participant's body, see compute_eye_location's
        # docstring.
        pose_target = compute_eye_location(
            self._workspace_seat_x, self._workspace_seat_y, request.eye_height_cm,
        )

        local_point = [float(v) for v in request.local_point]
        spring_params = {
            "link_name": request.link_name,
            "local_point": local_point,
            "target": [center["x"], center["y"], center["z"]],
            "stiffness": self._workspace_spring_stiffness,
            "damping": self._workspace_spring_damping,
            "rest_length": condition_params["rest_length"],
            "inner_radius": condition_params["inner_radius"],
            "outer_radius": condition_params["outer_radius"],
        }
        # position_center/position_radius (EXPERIMENTAL, see PoseSpring in
        # virtual_spring.py) reuse the SAME center/outer_radius spring_params
        # above already computed -- so the pose condition agrees with the
        # position condition's own tip spring on where the arm is supposed
        # to be, by construction, not by an operator manually copying two
        # numbers between two places -- but pose.yaml itself carries no
        # tip_spring: position_center/position_radius are a passive dead
        # zone (full authority inside, ramped toward zero beyond, see
        # PoseSpring.compute_torques), not an active pull toward that
        # point. An orientation spring with no position bound can pull the
        # tip well outside its intended workspace, which is why "pose" has
        # no separate position-pulling spring at all -- the dead-zone
        # center simply goes where a tip spring would have gone.
        pose_params = {
            "link_name": request.link_name,
            "local_point": local_point,
            "local_face_normal": list(self._workspace_pose_local_face_normal),
            "target": [pose_target["x"], pose_target["y"], pose_target["z"]],
            "stiffness": self._workspace_pose_stiffness,
            "damping": self._workspace_pose_damping,
            "position_center": [center["x"], center["y"], center["z"]],
            "position_radius": condition_params["outer_radius"],
            "position_stiffness": self._workspace_pose_position_stiffness,
        }
        # Damping-only -- no target_angle/stiffness, see write_condition_yaml's
        # docstring and this method's joint7 param comments above.
        joint7_spring_params = {
            "joint_name": self._workspace_joint7_name,
            "stiffness": 0.0,
            "damping": self._workspace_joint7_damping,
        }

        csv_path = os.path.join(data_dir, "measurements.csv")

        # Embedded in every condition's YAML so gen3_spring.launch.py can
        # route the rosbag into ~/gen3_study_data/<participant_id>/ with
        # condition_name labeling it straight from `config:=` alone --
        # see _make_record_rosbag_action's YAML fallback -- without also
        # needing a separate participant_id:=/condition_name:= on the
        # launch command line.
        rosbag_routing = {"participant_id": request.participant_id}

        try:
            write_condition_yaml(
                position_path, self._workspace_spring_name, spring_params,
                joint_spring_name=self._workspace_joint7_spring_name,
                joint_spring_params=joint7_spring_params,
                extra_params={**rosbag_routing, "condition_name": "position"},
            )
            write_condition_yaml(
                pose_path,
                include_pose=True,
                pose_name=self._workspace_pose_spring_name,
                pose_params=pose_params,
                extra_params={**rosbag_routing, "condition_name": "pose"},
            )
            write_condition_yaml(
                kt_path, extra_params={**rosbag_routing, "condition_name": "KT"},
            )
            log_measurement(
                csv_path, request.participant_id, request.eye_height_cm, request.arm_length_cm,
                center, condition_params, pose_target, position_path, pose_path,
            )
        except OSError as e:
            response.success = False
            response.message = f"Failed writing study condition files: {e}"
            response.already_exists = False
            response.position_path = ""
            response.pose_path = ""
            response.kt_path = ""
            response.warnings = []
            return response

        response.success = True
        response.message = "ok"
        response.already_exists = False
        response.position_path = position_path
        response.pose_path = pose_path
        response.kt_path = kt_path
        response.warnings = condition_params["warnings"]
        return response

    def _assign_condition_order_cb(self, request, response):
        id_error = validate_participant_id(request.participant_id)
        if id_error:
            response.success = False
            response.message = id_error
            response.first_condition = ""
            response.second_condition = ""
            response.third_condition = ""
            response.already_assigned = False
            return response

        data_dir = os.path.expanduser(request.data_dir or self._workspace_study_data_dir)
        assignments_path = os.path.join(data_dir, "condition_order.csv")

        try:
            first_condition, second_condition, third_condition, already_assigned = assign_condition_order(
                assignments_path, request.participant_id,
            )
        except (OSError, ValueError) as e:
            response.success = False
            response.message = f"Failed reading/writing condition order assignments: {e}"
            response.first_condition = ""
            response.second_condition = ""
            response.third_condition = ""
            response.already_assigned = False
            return response

        response.success = True
        response.message = "ok"
        response.first_condition = first_condition
        response.second_condition = second_condition
        response.third_condition = third_condition
        response.already_assigned = already_assigned
        return response

    def _log_event_cb(self, request, response):
        id_error = validate_participant_id(request.participant_id)
        if id_error:
            response.success = False
            response.message = id_error
            response.log_path = ""
            return response

        data_dir = os.path.expanduser(request.data_dir or self._workspace_study_data_dir)
        log_path = os.path.join(data_dir, request.participant_id, "event_log.csv")

        try:
            timestamp = log_event(log_path, request.event_text, request.condition, request.notes)
        except OSError as e:
            response.success = False
            response.message = f"Failed writing event log: {e}"
            response.log_path = ""
            return response

        note_suffix = f" Notes: {request.notes}" if request.notes.strip() else ""
        response.success = True
        response.message = f"Logged '{request.event_text}' ({request.condition}) at {timestamp}.{note_suffix}"
        response.log_path = log_path
        return response


def main(args=None):
    rclpy.init(args=args)
    node = StudyControlPanelNode()
    executor = MultiThreadedExecutor(num_threads=8)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
