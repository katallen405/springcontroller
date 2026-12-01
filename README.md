# springcontroller

A ROS 2 package implementing virtual spring impedance control for robot arms.
Each spring pulls a point on a robot link toward a fixed target in world space,
producing joint torques via the Jacobian-transpose method. Supports two arms:
UR3e (via `forward_effort_controller`) and Kinova Gen3 (via `gen3_torque_control`).

**Don't confuse these two enable services** — they control different things:
- `/virtual_spring_node/enable` — turns spring *forces* on/off. The arm stays
  under torque control (still gravity-compensated on Gen3), springs just stop
  pulling.
- `/gen3_torque_control/enable` (Gen3 only) — turns torque control itself
  on/off. Disabling this drops the arm back to Kortex position hold; it's
  what `virtual_spring_node`'s fail-safe calls automatically if spring
  computation starts failing repeatedly.

## Quick reference

**UR3e** (hardware already does gravity comp) — `ur3e_spring.launch.py` starts
`virtual_spring_node` and `torque_relay` together:
```bash
ros2 launch springcontroller ur3e_spring.launch.py \
  urdf_path:=/path/to/flat_urdf config:=/path/to/springs.yaml
```

**Kinova Gen3** (via `gen3_torque_control`, no hardware gravity comp):
```bash
# Terminal 1 — Kortex low-level torque interface. The remap is required:
# without it gen3_torque_node publishes on plain /joint_states, which
# nothing here listens to, and virtual_spring_node silently never resolves
# a spring target.
ros2 run gen3_torque_control gen3_torque_node --ros-args \
  -r joint_states:=/kinova/joint_states_lowlevel

# Terminal 2 — spring controller. enable_torque_control:=true waits (up to
# 10s) for virtual_spring_node to come up and publish valid torques, then
# auto-enables torque mode -- refusing if the resting pose already reads as
# unsafe (see enable_torque_control_allow_danger below). Defaults to false:
# leave it off to review things first, then enable manually (see below).
ros2 launch springcontroller gen3_spring.launch.py enable_torque_control:=true

# Manual enable/disable at any time (this is also what the fail-safe calls
# automatically if spring computation starts failing repeatedly):
ros2 service call /gen3_torque_control/enable std_srvs/srv/SetBool "{data: true}"
ros2 service call /gen3_torque_control/enable std_srvs/srv/SetBool "{data: false}"
```

See [Launch](#launch) below for the full set of arguments (`srdf_path`,
`add_gravity_compensation`, `torque_control_service`, etc), and
[CLI reference](#cli-reference) for the complete set of monitoring, runtime
spring-management, and manual-testing commands.

## Dependencies

- ROS 2 Humble (or later, also tested with Kilted)
- `pinocchio`, `numpy<2`, `meshcat` (only needed for `armviz.py`)

### Python venv

This package needs a `--system-site-packages` venv (to see ROS's own
`rclpy` etc. alongside pip-installed packages like `pinocchio`/`meshcat`).
One venv, shared by the whole project — **not** a generic do-everything ROS
venv — so it's easy to recreate on another machine:

```bash
python3 -m venv --system-site-packages ~/.springcontroller_venv
source ~/.springcontroller_venv/bin/activate
pip install "numpy<2" --force-reinstall
pip install meshcat   # only needed for armviz.py
```

The convention here is `~/.springcontroller_venv`. **If you name yours
differently, you need to update every one of these places** — getting this
wrong is a silent-failure trap (things run against the wrong Python with
confusing missing-module errors), not a loud one:

| File | What to change |
|---|---|
| `springcontroller/virtual_spring_node.py` | shebang (line 1) |
| `test/armviz.py` | shebang (line 1) |
| `launch/gen3_spring.launch.py` | `SPRINGCONTROLLER_VENV_PYTHON` constant |
| `launch/ur3e_spring.launch.py` | `SPRINGCONTROLLER_VENV_PYTHON` constant |

The shebangs only matter if you ever run a script directly (e.g.
`./armviz.py`) — `ros2 run`/`ros2 launch` go through colcon's installed
entry points or the explicit venv path in the launch files instead, so
those are the ones that actually matter for normal use. Quick way to check
you got all of them:
```bash
grep -rn "springcontroller_venv" --include="*.py" .
```


## Build
```bash
cd ~/ros2_ws/src
git clone <this repo>
cd ~/ros2_ws
rosdep install --from-paths src --ignore-src -r -y
colcon build --packages-select springcontroller springcontroller_interfaces
source install/setup.bash
```

## Configure springs

Edit `config/springs.yaml` to define your springs:

```yaml
/**:
  ros__parameters:
    spring_names: [tip_spring]
    springs:
      tip_spring:
        link_name:   "tool0"
        local_point: [0.0, 0.0, 0.1]
        target:      [0.5, 0.0, 0.8]
        stiffness:   120.0
        damping:     8.0
        rest_length: 0.0
```

`link_name` must match a frame name in your URDF. See [springs.yaml
structure](#springsyaml-structure) below for a fully worked UR3e and Gen3
example, including `inner_radius`/`outer_radius`.

### Joint springs

A `VirtualSpring` pulls a Cartesian point toward a Cartesian target via the
Jacobian transpose -- which means it can be structurally blind to certain
joint rotations. A joint whose axis passes through the spring's attachment
point (e.g. a wrist joint under a coaxial tool flange) can rotate freely
without moving that point at all, so the spring supplies exactly zero
restoring torque there no matter how far it drifts. `JointSpring` fills
that gap: it pulls one joint directly toward a target angle, independent
of any link's Cartesian pose.

```yaml
/**:
  ros__parameters:
    joint_spring_names: [wrist_center]
    joint_springs:
      wrist_center:
        joint_name: "joint_7"
        stiffness:  2.0   # N*m/rad
        damping:    0.3   # N*m*s/rad
        # target_angle omitted -> defaults to the joint's current angle at
        # load time (a soft "hold here" spring). Set it explicitly for a
        # fixed target instead.
```

Add both `springs` and `joint_springs` blocks to the same config file to
use them together -- they're summed into the same total torque. Runtime
target updates: `~/joint_target/<name>` (`std_msgs/Float64`, radians),
mirroring `~/target/<name>` for Cartesian springs. Add/remove at runtime via
`~/add_joint_spring` (`springcontroller_interfaces/AddJointSpring`) and the
existing `~/remove_spring` (name-based, works for either spring type).

### Pose springs (EXPERIMENTAL)

A `VirtualSpring` pulls a point toward a target -- it can't express "keep
this face pointed at that point" without also dragging the attachment point
toward it. `PoseSpring` does the opposite: it aligns a direction fixed in a
link's local frame (a "face normal") with the direction from the
attachment point to a target world point, using only the rotational
Jacobian to build the restoring torque, and re-aims every cycle from the
*current* attachment position, so it keeps pointing at the target as the
arm/block moves rather than holding a rotation frozen at load time.

Unlike a pure orientation-only spring, this torque is not guaranteed to
leave the attachment point still -- on a serial chain, most joint-torque
directions that correct orientation also move the point. `PoseSpring` is a
hybrid: it couples the orientation correction to an explicit position
constraint (`position_center`/`position_radius`), splitting the torque
into a null-space-safe part (provably never moves the point, always
applied at full strength) and the remainder, which is scaled down only
once the attachment point would be pulled outside `position_radius` of
`position_center`. Both fields are **required**, same as `target` -- there
is no default that reproduces unconstrained drift.

```yaml
/**:
  ros__parameters:
    pose_spring_names: [face_participant]
    pose_springs:
      face_participant:
        link_name:         "end_effector_link"
        local_point:        [0.0, 0.0, 0.1]   # gripper/block center, link-local (m)
        local_face_normal:  [0.0, 0.0, 1.0]   # the block's working face, link-local
        target:              [0.6, 0.4, 0.5]   # e.g. the participant's measured face position (m)
        stiffness:          2.0                # N*m/rad
        damping:            0.2                # N*m*s/rad
        position_center:    [0.3, 0.0, 0.4]   # e.g. a paired VirtualSpring's own target (m)
        position_radius:    0.12                # m
```

Unlike `joint_springs`' `target_angle` or `springs`' `target`, `target`
here has **no safe default** and must be set explicitly -- it's an
external real-world point (e.g. a person's face), not something inferable
from the arm's own pose, so an unconfigured spring fails to load rather
than aiming at whatever the zero/neutral pose happens to imply. The same
applies to `position_center`/`position_radius`. Add it to the same config
file as `springs`/`joint_springs` to sum all three into one total torque.
Runtime target updates: `~/target/<name>` (`geometry_msgs/
PointStamped`), same topic Cartesian springs use. Add/remove at runtime via
`~/add_pose_spring` (`springcontroller_interfaces/AddPoseSpring`)
and the existing `~/remove_spring`.

### Follow a planned trajectory (FollowJointTrajectory)

`virtual_spring_node` serves `/spring_trajectory_controller/follow_joint_trajectory`
(`control_msgs/FollowJointTrajectory`), so MoveIt can execute a plan
*compliantly*: a 6-DOF end-effector spring's anchor slides along the plan
(anchor = FK of the planned joints, with the planned velocity as
feed-forward), and the arm follows it while staying pushable. A weak
nullspace pull toward the planned joint angles keeps the elbow on the plan.
Code: `trajectory_spring.py` (math, ROS-free) and `trajectory_action.py`
(action server).

- **Requires torque control ENABLED** and the spring ramp finished; MoveIt
  never switches modes. A goal is aborted with the reason otherwise. In
  `gen2_moveit_config` the controller is `spring_trajectory_controller`
  (`default: false` — select it per execution).
- **Held back = it waits.** If the tracking spring pulls harder than
  `trajectory_spring.pause_force_n` (24 N) / `pause_moment_nm` (5 N·m) —
  in effect, someone pushes harder than that — trajectory time stops and
  the anchor waits; it resumes below 60 % of those. Held longer than
  `pause_timeout_sec` (10 s) → aborted, and the anchor re-seeds where the
  arm is (it never snaps toward where the plan had got to).
- **Done = the holding spring is content.** After the plan's end it
  succeeds when the spring that holds the gripper afterwards (the
  same-link tip-hold spring, else the tracking spring) would pull at most
  `goal_force_tolerance_n` (4 N) and the rotation at most
  `goal_moment_tolerance_nm` (1.2 N·m): the allowed error follows from
  spring strength. Joints aren't checked unless a goal asks. The result
  message says which springs now hold the gripper; `~/trajectory/state`
  carries the live spring parameters. Details and every parameter:
  [torque-mode-trajectory-following.md](torque-mode-trajectory-following.md).
- **World-frame goals:** `/spring_trajectory_controller/follow_anchor_path`
  (`springcontroller_interfaces/action/FollowAnchorPath`) moves the spring's
  anchor through points in any TF frame, no IK; orientation is free unless
  you hold individual rotation axes. See the same doc.
- **Collision clamp / `~/enable(false)` / torque disabled** mid-trajectory →
  aborted, anchor re-seeded at the current pose. DANGER scaling applies to
  this spring like any other; gravity comp is never touched.
- **When it ends** the spring keeps holding the final pose (`HOLDING`) until
  the next goal or `ros2 service call /virtual_spring_node/trajectory/release
  std_srvs/srv/Trigger`, which re-anchors any Cartesian spring on the same
  link (e.g. the Gen2 tip-hold spring) at the current position and
  cross-fades back to it. Those springs are faded out (not disabled) while a
  trajectory runs.
- Goals whose planned end-effector speed exceeds
  `trajectory_spring.max_ee_speed_mps` (0.25) are rejected — plan with a
  lower velocity scaling.
- Status: `~/trajectory/state` (JSON: state, trajectory time, errors).

Parameters (`trajectory_spring.*`): `link` (default: first of
`end_effector_link`, `j2s7s300_ee_link`, `tool0` in the URDF), `local_point`,
`stiffness` 300 N/m, `damping` 30 N·s/m, `rot_stiffness` 10 N·m/rad,
`rot_damping` 0.2 N·m·s/rad, `null_stiffness` 2, `null_damping` 0.5,
`max_force` 40 N, `max_moment` 5 N·m, `pause_force_n` 24 N,
`pause_moment_nm` 5 N·m, `goal_force_tolerance_n` 4 N,
`goal_moment_tolerance_nm` 1.2 N·m, `goal_tolerance_rad` 0 (off),
`goal_time_tolerance_sec` 2, `start_tolerance_rad` 0.05, `crossfade_sec` 1.

**Keep `rot_damping` low.** Torque is held for a whole control tick, so a
damper on a low-inertia joint overshoots once b·Δt/I ≳ 2. On the Gen2
(100 Hz; joint 7 carries only the gripper) `rot_damping` = 1.0 drives the
wrist into a ~9 rad/s limit cycle in simulation; 0.05–0.2 tracks within
~1 mm. Raise it on hardware only in small steps.

## Launch

### Kinova Gen3 (via gen3_torque_control node)

`gen3_spring.launch.py driver:=ros2_kortex` instead targets Kinova's
`ros2_kortex` driver with the effort-mode fork (`katallen405/ros2_kortex`,
branch `effort-torque-mode`, launched with
`effort_controller:=effort_controller`): joint states come from
`/joint_states`, `torque_relay` publishes to `/effort_controller/commands`,
and `gen3_torque_control`'s `ros2_kortex_torque_switch` provides the same
enable/status interface. That path is **not yet tested on the arm** (see the
fork's `kortex_driver/TESTING_EFFORT_MODE.md`). The default,
`driver:=gen3_torque_control`, is unchanged.

`ROS_LOCALHOST_ONLY=1` must be set wherever `gen3_torque_node` runs (this
should already be the case if it's set in your shell profile, e.g.
`~/.bashrc` -- see `gen3_spring.launch.py`'s copy of this same setting for
why). `gen3_torque_node` is normally started with a plain `ros2 run`, not
through a launch file, so nothing else can set this for you here.
Without it, a physical E-STOP kills the arm's dedicated Ethernet link,
and Cyclone DDS -- not restricted off that interface -- hangs *every*
ROS2 node on the machine trying to use it for its own
discovery/shutdown traffic, needing `SIGKILL` across the board (even
nodes with nothing to do with the robot, like plain `ros2 bag record`).

```bash
# Terminal 1 — start the Kinova torque interface. The -r remap is required:
# virtual_spring_node and armviz both listen on joint_states_topic (default
# /kinova/joint_states_lowlevel below), not plain /joint_states. Without
# this remap, gen3_torque_node's joint states never reach either of them --
# silently: no error, just no spring torque and nothing in the visualizer.
ros2 run gen3_torque_control gen3_torque_node --ros-args \
    -r joint_states:=/kinova/joint_states_lowlevel

# Terminal 2 — start the spring controller
ros2 launch springcontroller gen3_spring.launch.py

# Terminal 3 — enable torque mode (or pass enable_torque_control:=true above
# to have the launch file do this automatically once virtual_spring_node is
# confirmed publishing valid torques)
ros2 service call /gen3_torque_control/enable std_srvs/srv/SetBool "{data: true}"
```

Optional overrides:
```bash
ros2 launch springcontroller gen3_spring.launch.py \
    urdf_path:=/path/to/flat_urdf.urdf \
    config:=/path/to/gen3_springs.yaml \
    srdf_path:=/path/to/gen3.srdf
```

Launch arguments (all optional, shown with their defaults):

| Argument | Default | Description |
|---|---|---|
| `urdf_path` | `flat_urdf_files/gen3_kinova_flat.urdf` | URDF for pinocchio; includes the gripper so its mass counts toward gravity comp |
| `config` | `config/gen3_springs.yaml` | Springs configuration YAML |
| `joint_states_topic` | `/kinova/joint_states_lowlevel` | Topic `gen3_torque_node` actually publishes joint states on when started with its documented `-r joint_states:=...` remap (see above); both `virtual_spring_node` and `armviz` remap their `/joint_states` subscription to this one argument |
| `srdf_path` | Gen3 MoveIt config SRDF | Excludes adjacent-link pairs (e.g. `base_link`/`shoulder_link`) from self-collision checks |
| `add_gravity_compensation` | `true` | Gen3 has no hardware gravity comp, so this stays on unlike the UR3e |
| `torque_control_service` | `/gen3_torque_control/enable` | `SetBool` service used both to auto-enable torque control and by the fail-safe to disable it again |
| `torque_status_topic` | `/gen3_torque_control/status` | `ENABLED`/`DISABLED` status `virtual_spring_node` watches to trigger the spring-force ramp below; empty disables ramping |
| `spring_ramp_duration_sec` | `1.5` | Seconds spring-force torque ramps from 0 to full after each torque-enable event on `torque_status_topic`. Gravity comp is never ramped — a full-torque gravity-comp step ramped in the past dropped the arm toward the table |
| `enable_torque_control` | `false` | If `true`, auto-call `torque_control_service` with `data:true` once `virtual_spring_node` is confirmed publishing valid torques (up to 10s), via `wait_and_enable_torque.py` |
| `enable_torque_control_allow_danger` | `false` | If `false` (default), an `enable_torque_control:=true` auto-enable refuses to proceed while `~/safety_status` reports `DANGER`/`COLLISION` at the resting pose. Set `true` only when deliberately testing from a near-collision pose |
| `armviz` | `false` | If `true`, also launch `armviz.py` (see [Visualization](#visualization)) |
| `meshcat_zmq_url` | `tcp://127.0.0.1:6001` | zmq URL for a dedicated meshcat-server this launch file starts when `armviz:=true`, so other processes (e.g. a UI's embedded meshcat iframe) reach a stable URL instead of a random port |
| `meshcat_port` | `7101` | HTTP/static-asset port for that pinned meshcat-server; viewer is at `http://localhost:<meshcat_port>/static/` |
| `record_rosbag` | `true` | Record torque/state/status topics plus `/rosout` to a rosbag under `rosbag_dir` for the launch's duration. Purely additive (a subscriber, not in the control path) |
| `rosbag_dir` | `~/gen3_bags` | Directory bag files are written under; a non-default override must already exist |

To use a custom springs config:
```bash
ros2 launch springcontroller gen3_spring.launch.py config:=/path/to/your_springs.yaml
```

Spring link names for the Gen3 7-DOF: `base_link`, `shoulder_link`, `half_arm_1_link`,
`half_arm_2_link`, `forearm_link`, `spherical_wrist_1_link`, `spherical_wrist_2_link`,
`bracelet_link`, `end_effector_link`. Edit `config/gen3_springs.yaml` to configure.

**Gripper links work as attachment points too.** `locked_joint_names` (see
above) locks the Robotiq joints rather than removing them, so
`robotiq_85_base_link`, `robotiq_85_left_finger_tip_link`,
`robotiq_85_right_finger_tip_link`, etc. all remain valid frames — the
gripper just moves rigidly with the wrist as far as the Jacobian/gravity
math is concerned, same as a fixed tool flange. Prefer `end_effector_link`
or `robotiq_85_base_link` (the mounting plate) for a general end-effector
attachment: those don't move when the fingers open/close, so they're exact.
A fingertip link is only as accurate as the gripper's actual open/closed
state matches the neutral pose the model was built with — the locked
joints aren't measured at runtime, so if the real gripper position varies,
a fingertip attachment point will be slightly off.

**Fail-safes:** two independent one-shot triggers both call
`torque_control_service` with `data:false`, switching the arm back to
Kortex position hold. Neither auto-recovers — both require a manual
re-enable afterward.
- **Computation failure** — spring computation fails repeatedly (e.g. a
  persistent self-collision or computation error).
- **Collision-clamp grace period** — the [collision safety
  clamp](#collision-safety-clamp) auto-disabled springs (`DANGER`/
  `COLLISION`) and they've stayed disabled for `collision_disable_grace_sec`
  (default 30s) without an explicit `~/enable(true)`. Prevents gravity-comp-
  only drift from slowly walking the arm back into whatever it just cleared
  while the operator is still reaching the UI. Re-arms on every fresh
  auto-disable episode, not just the first one per session.

Topic flow:
```
/kinova/joint_states_lowlevel → virtual_spring_node → torque_relay → /kinova/joint_torque_command
```
(`joint_states_topic` launch argument above — see there if you're remapping to something else.)

### Collision safety clamp

On every control tick, `virtual_spring_node` checks self/scene collision
distance against the springs' target torques and publishes the result on
`~/safety_status` as a `SAFE`/`DANGER`/`COLLISION`-prefixed string (see
`_publish_safety_status` in `virtual_spring_node.py`). Gravity compensation
is never touched by this clamp — only the spring-force contribution is
affected, so the arm holds position rather than sagging at the worst moment:

- **`SAFE`** — no scaling; full spring + gravity-comp torques as computed.
- **`DANGER`** — a self/scene link pair has closed inside the danger-zone
  distance. Spring torque is scaled down by `collision.scale_factor`
  (0–1, tighter as the pair gets closer); gravity comp stays at full
  magnitude.
- **`COLLISION`** — a pair is inside the hard-clamp distance. Spring torque
  is zeroed entirely; gravity comp still stays at full magnitude.

This clamp runs continuously and applies regardless of how torque control
was enabled — it is a separate mechanism from `springcontroller_ui`'s
pre-flight interlock, which only decides whether the *transition* into
torque control is allowed to begin (see `EnableTorqueControl`'s
`allow_danger` field in `orchestration_node.py`). Overriding that interlock
lets torque control start while `DANGER`/`COLLISION` is active; it does not
change this clamp's behavior once running.

### Collision scene objects

Static scene objects (tables, fixtures) for the self/scene-collision safety
hard-clamp aren't declared in the launch file directly — they live in a YAML
scene file, and the launch file just tells `virtual_spring_node` to load one
via its `~/load_collision_scene` service, ~3s after startup. See
`config/gen3_collision_scene.yaml` for the schema:

```yaml
objects:
  my_fixture:
    shape: box              # "box" or "cylinder"
    dimensions: [0.4, 0.3, 0.6]   # box: [x, y, z] full side lengths (m)
                                    # cylinder: [height, radius] (m)
    frame_id: "world"        # informational only -- no TF lookup
    pose:
      position: [0.5, -0.3, 0.3]
      orientation: [0.0, 0.0, 0.0, 1.0]
    exclude_links: []        # optional, YAML-only: URDF link names to skip
                              # pairing against this object
```

Point the launch file at it and turn loading on (both default off, so a
stale or placeholder scene file never silently clamps torques):
```bash
ros2 launch springcontroller gen3_spring.launch.py \
    collision_scene:=/path/to/your_scene.yaml \
    load_collision_scene:=true
```

| Argument | Default | Description |
|---|---|---|
| `collision_scene` | `config/gen3_collision_scene.yaml` | Scene collision-objects YAML |
| `load_collision_scene` | `false` | If `true`, load `collision_scene` via `~/load_collision_scene` ~3s after startup |

For a *live/moving* object (e.g. a tracked person), skip the YAML and
publish `moveit_msgs/CollisionObject` ADD/MOVE/REMOVE messages to
`~/collision_object` directly — same code path as the YAML loader, and the
`id` used on ADD is what a later MOVE/REMOVE must match.

**`exclude_links` gotcha:** without it, an object placed near a link that's
always close to it in normal operation (e.g. `base_link` against the table
it's mounted to) registers a permanent few-cm near-miss and blanket-scales
torques for no real reason. Both example scene files exclude `base_link`
against the table for this reason — see `add_environment_object`'s
docstring in `urdf_arm_configuration.py`.

This mechanism isn't Gen3-specific (`virtual_spring_node` and
`urdf_arm_configuration` implement it generically), but only
`gen3_spring.launch.py` currently wires up the `collision_scene` /
`load_collision_scene` launch arguments — on UR3e, call
`~/load_collision_scene` or publish to `~/collision_object` directly.

### UR3e (via forward_effort_controller)

```bash
# ur3e_spring.launch.py starts both virtual_spring_node and torque_relay
# (formerly named virtual_spring.launch.py, and formerly required running
# torque_relay separately with ur3e_relay.yaml -- that's bundled in now).
ros2 launch springcontroller ur3e_spring.launch.py \
    urdf_path:=/path/to/flat_urdf config:=/path/to/springs.yaml
```

Launch arguments:

| Argument | Default | Description |
|---|---|---|
| `urdf_path` | `""` | Fallback URDF for pinocchio, only used when nothing publishes `/robot_description` (the UR driver does) |
| `config` | `config/springs.yaml` | Springs configuration YAML |
| `armviz` | `false` | If `true`, also launch `armviz.py` (see [Visualization](#visualization)) |

`torque_relay`'s joint order (`ur3e_shoulder_pan_joint`, ...) is fixed to
the UR3e's 6 joints -- see `UR3E_JOINT_ORDER` in `ur3e_spring.launch.py` if
you need to change it.

Topic flow:
```
/joint_states → virtual_spring_node → torque_relay → /forward_effort_controller/commands
```

### Other ros2_control robots

Neither `ur3e_spring.launch.py` nor `gen3_spring.launch.py` is generic --
both hardcode their robot's joint order and topic names. For a different
`ros2_control`-based arm, run `virtual_spring_node` and `torque_relay`
separately (or copy `ur3e_spring.launch.py` as a starting template):

```bash
ros2 run springcontroller virtual_spring_node --ros-args \
    -p urdf_path:=/path/to/flat_urdf -p config_path:=/path/to/springs.yaml
```

Separately:
```bash
ros2 launch springcontroller torque_relay.launch.py joint_order:="[joint1, joint2, ...]"
```


## Visualization

`armviz.py` (in `test/`) is a MeshCat-based 3D visualizer -- opens in a
browser, shows the robot plus live spring attachment points, targets, and
the line between them, plus any [collision scene objects](#collision-scene-objects)
(translucent gray) currently loaded on `virtual_spring_node`. Not RViz --
`virtual_spring_node` doesn't currently publish scene state in a form RViz
understands (e.g. a `moveit_msgs/PlanningScene`), only the
`~/collision_object_state` echo armviz consumes. Needs `meshcat` installed
in the venv (see [Python venv](#python-venv)).

Launch it alongside either robot with `armviz:=true`, or run it standalone:
```bash
ros2 launch springcontroller gen3_spring.launch.py armviz:=true
ros2 launch springcontroller ur3e_spring.launch.py armviz:=true

# standalone
python3 test/armviz.py --urdf /path/to/flat_urdf
```

`--urdf` is required for the standalone form. When launched via `ros2
launch`, it's set to the same `urdf_path` as `virtual_spring_node`, and its
`/joint_states` subscription is remapped to the same `joint_states_topic`
argument `virtual_spring_node` uses on Gen3 (default
`/kinova/joint_states_lowlevel` -- plain `/joint_states` is already right
for UR3e, which has no such argument). Both remaps come from the one
argument specifically so they can't drift out of sync with each other --
two hardcoded copies drifting apart looks exactly like "armviz never
shows a target" with no error anywhere.

`armviz`'s own log output is throttled: it prints `no target yet` once per
spring while unresolved, not on every ~20Hz redraw tick, and its
`~/springs_updated`/`~/target/<name>` subscriptions are transient-local to
match `virtual_spring_node`'s publishers -- so a late-starting `armviz`
still picks up state published before it connected, instead of only
recovering via its `ros2 param get` bootstrap retry (or missing it
outright).

Press `f` in its terminal to toggle display of every available attachment
frame as a labeled dot -- useful for picking a `link_name` for a spring.


## Topics

| Topic | Type | Description |
|---|---|---|
| `/joint_states` (sub) | `sensor_msgs/JointState` | Arm joint positions + velocities. Global, not private (`/joint_states`, not `~/joint_states`) — remapped on Gen3 via the `joint_states_topic` launch argument (default `/kinova/joint_states_lowlevel`), see [Kinova Gen3](#kinova-gen3-via-gen3_torque_control-node) |
| `~/joint_torques` (pub) | `sensor_msgs/JointState` | Spring torques in effort field |
| `~/springs_updated` (pub, transient-local) | `std_msgs/String` | JSON array of every currently-loaded spring name (Cartesian, joint, or pose), republished in full on every add/remove — a late-joining consumer like `armviz.py` sees the current list immediately instead of missing whatever was already loaded |
| `~/target/<spring_name>` (sub + pub, transient-local) | `geometry_msgs/PointStamped` | Sub: move a Cartesian or pose spring's target at runtime. Pub: broadcasts the resolved target (on load, on resolution against the arm's real pose, and on `add_spring`/`add_pose_spring`) so a late-joining consumer sees the current target instead of missing it |
| `~/attachment/<spring_name>` (sub) | `geometry_msgs/PointStamped` | Move a Cartesian or pose spring's attachment point at runtime |
| `~/joint_target/<spring_name>` (sub) | `std_msgs/Float64` | Move a joint spring's target angle (rad) at runtime |
| `~/collision_object` (sub) | `moveit_msgs/CollisionObject` | ADD/MOVE/REMOVE a scene collision object at runtime — see [Collision scene objects](#collision-scene-objects) |
| `~/collision_object_state` (pub, transient-local) | `moveit_msgs/CollisionObject` | Echoes every applied ADD/APPEND/MOVE/REMOVE (from either the topic above or the YAML loader), so a late-joining consumer like `armviz.py` can reconstruct current scene state |
| `~/safety_status` (pub) | `std_msgs/String` | `SAFE`/`DANGER`/`COLLISION`-prefixed self/scene collision status, published every control tick — see [Collision safety clamp](#collision-safety-clamp) |

## Services

| Service | Type | Description |
|---|---|---|
| `~/enable` | `std_srvs/SetBool` | Enable / disable all springs |
| `~/set_gravity_compensation` | `std_srvs/SetBool` | Toggle gravity compensation at runtime without restarting |
| `~/add_spring` | `springcontroller_interfaces/AddSpring` | Add a Cartesian spring at runtime |
| `~/add_joint_spring` | `springcontroller_interfaces/AddJointSpring` | Add a joint spring at runtime |
| `~/add_pose_spring` | `springcontroller_interfaces/AddPoseSpring` | Add a pose spring at runtime |
| `~/update_spring` | `springcontroller_interfaces/UpdateSpring` | Change an existing spring's stiffness/damping by name (any type) |
| `~/remove_spring` | `springcontroller_interfaces/RemoveSpring` | Remove a spring by name (any type) |
| `~/load_collision_scene` | `springcontroller_interfaces/LoadCollisionScene` | Load scene collision objects from YAML — see [Collision scene objects](#collision-scene-objects) |
| `~/check_collision_at` | `springcontroller_interfaces/CheckCollisionAtAngles` | Check self/scene collision distance at a given joint configuration, without moving the arm |


## Using the library directly

```python
from springcontroller.virtual_spring import VirtualSpring
from springcontroller.urdf_arm_configuration import URDFArmConfiguration
import numpy as np

arm = URDFArmConfiguration("/path/to/robot.urdf", q=np.zeros(6))
spring = VirtualSpring(
    link_name="tool0",
    local_attachment_point=np.array([0.0, 0.0, 0.1]),
    target_world_point=np.array([0.5, 0.0, 0.8]),
    stiffness=120.0,
    damping=8.0,
)
torques = spring.compute_torques(arm)
```

## Tests

```bash
colcon test --packages-select springcontroller
colcon test-result --verbose
```

The tests live in `test/` at the repository root, so plain pytest from the
repo root also works (`test/conftest.py` puts this source tree ahead of any
installed copy):

```bash
python3 -m pytest test/
```

`test_trajectory_spring.py` and `test_trajectory_action_node.py` include
closed-loop simulations (pinocchio forward dynamics; the node test runs the
real `virtual_spring_node` on sim time against a simulated Gen2) — no
hardware.

## CLI reference

Quick reference for every `virtual_spring_node` command, covering both
supported arms. **Monitoring** and **manual torque test** are robot-specific
(split into UR3e / Gen3 subsections) since the underlying topics and control
stack differ; launching is covered above in [Launch](#launch). Everything
from **Enable / disable all springs** onward operates on
`virtual_spring_node`'s own topics/services (`/virtual_spring_node/...`),
which are identical regardless of which arm is running underneath.

### Monitoring — UR3e

```bash
# Watch torques being published
ros2 topic echo /virtual_spring/joint_torques

# Watch what the relay sends to the controller
ros2 topic echo /forward_effort_controller/commands

# Watch end effector position (from TF)
ros2 run tf2_ros tf2_echo ur3e_base_link ur3e_tool0 | grep -E "At time|Translation"

# List all active parameters
ros2 param list /virtual_spring_node

# Check a specific parameter
ros2 param get /virtual_spring_node springs.tip_spring.stiffness
```

### Monitoring — Kinova Gen3

```bash
# Watch torques being published (note: no remap on Gen3, unlike UR3e above)
ros2 topic echo /virtual_spring_node/joint_torques

# Watch what the relay sends to gen3_torque_control
ros2 topic echo /kinova/joint_torque_command

# Watch raw feedback from the Kortex cyclic loop (joint_states_topic
# argument's default -- see the -r remap gen3_torque_node needs above)
ros2 topic echo /kinova/joint_states_lowlevel

# Watch torque-control enable state
ros2 topic echo /gen3_torque_control/status

# List all active parameters
ros2 param list /virtual_spring_node

# Check a specific parameter
ros2 param get /virtual_spring_node springs.tip_spring.stiffness
```

### Torque control enable / disable (Gen3 only)

```bash
# Enable torque control (arm starts responding to computed torques)
----DO NOT DO THIS UNLESS GRAVITY COMPENSATION IS ACTIVE----
ros2 service call /gen3_torque_control/enable std_srvs/srv/SetBool "{data: true}"

# Disable torque control (arm drops back to Kortex position hold)
ros2 service call /gen3_torque_control/enable std_srvs/srv/SetBool "{data: false}"

# Clear arm faults
ros2 service call /gen3_torque_control/clear_faults std_srvs/srv/Trigger
```

### Enable / disable all springs

```bash
# Disable
ros2 service call /virtual_spring_node/enable std_srvs/srv/SetBool "{data: false}"

# Enable
ros2 service call /virtual_spring_node/enable std_srvs/srv/SetBool "{data: true}"
```

### Toggle gravity compensation

```bash
ros2 service call /virtual_spring_node/set_gravity_compensation std_srvs/srv/SetBool "{data: true}"
```

### Check collision at a candidate joint configuration

Runs the same self/scene collision check as the live clamp, but against a
given joint configuration instead of the arm's current pose -- useful for
vetting a target before moving there.

```bash
ros2 service call /virtual_spring_node/check_collision_at \
    springcontroller_interfaces/srv/CheckCollisionAtAngles "{
        joint_angles_rad: [0.0, 0.3, 0.0, -1.5, 0.0, 1.0, 1.57]
    }"
```

### Add a spring

```bash
ros2 service call /virtual_spring_node/add_spring \
    springcontroller_interfaces/srv/AddSpring "{
        name: 'my_spring',
        link_name: 'ur3e_tool0',
        local_point: [0.0, 0.0, 0.0],
        target: [0.2, 0.1, 0.4],
        stiffness: 50.0,
        damping: 0.0,
        rest_length: 0.0,
        inner_radius: 0.0,
        outer_radius: 0.0
    }"
```

### Add a joint spring

Pulls a single joint toward a target angle directly -- no Jacobian, so it
supplies restoring torque on rotational axes a Cartesian spring can be
structurally blind to (e.g. a wrist joint coaxial with the spring's
attachment point). See [Joint springs](#joint-springs) above for the full
explanation.

```bash
ros2 service call /virtual_spring_node/add_joint_spring \
    springcontroller_interfaces/srv/AddJointSpring "{
        name: 'wrist_center',
        joint_name: 'joint_7',
        target_angle: 0.0,
        stiffness: 2.0,
        damping: 0.3
    }"
```

### Add a pose spring (EXPERIMENTAL)

Aligns a link-local face normal with the direction toward a fixed world
point, using the rotational Jacobian to build the torque, bounded to a
radius of a position goal so it doesn't drag the attachment point
arbitrarily far to correct orientation. See [Pose springs](#pose-springs-experimental)
above for the full explanation.

```bash
ros2 service call /virtual_spring_node/add_pose_spring \
    springcontroller_interfaces/srv/AddPoseSpring "{
        name: 'face_participant',
        link_name: 'end_effector_link',
        local_point: [0.0, 0.0, 0.1],
        local_face_normal: [0.0, 0.0, 1.0],
        target: [0.6, 0.4, 0.5],
        stiffness: 2.0,
        damping: 0.2,
        position_center: [0.3, 0.0, 0.4],
        position_radius: 0.12
    }"
```

### Update a spring's stiffness/damping

Also name-based and type-agnostic, like remove:

```bash
ros2 service call /virtual_spring_node/update_spring \
    springcontroller_interfaces/srv/UpdateSpring "{
        name: 'my_spring', stiffness: 80.0, damping: 2.0
    }"
```

### Remove a spring

Works for any spring type -- it's name-based, not type-specific.

```bash
ros2 service call /virtual_spring_node/remove_spring \
    springcontroller_interfaces/srv/RemoveSpring "{name: 'my_spring'}"
```

### Move a spring target at runtime

```bash
ros2 topic pub --once /virtual_spring_node/target/tip_spring \
    geometry_msgs/msg/PointStamped "{
        header: {frame_id: 'world'},
        point: {x: -0.3, y: 0.2, z: 0.5}
    }"
```

### Move a joint spring target at runtime

```bash
ros2 topic pub --once /virtual_spring_node/joint_target/wrist_center \
    std_msgs/msg/Float64 "{data: 0.5}"
```

### Move a spring attachment point at runtime

```bash
ros2 topic pub --once /virtual_spring_node/attachment/tip_spring \
    geometry_msgs/msg/PointStamped "{
        header: {frame_id: 'ur3e_tool0'},
        point: {x: 0.0, y: 0.0, z: 0.05}
    }"
```

### Change spring parameters at runtime

```bash
# Change stiffness
ros2 param set /virtual_spring_node springs.tip_spring.stiffness 100.0

# Change damping
ros2 param set /virtual_spring_node springs.tip_spring.damping 2.0

# Change rest length
ros2 param set /virtual_spring_node springs.tip_spring.rest_length 0.05

# Change target
ros2 param set /virtual_spring_node springs.tip_spring.target "[-0.3, 0.2, 0.4]"
```

> Note: parameter changes update the stored value but do NOT hot-reload the spring
> object itself. Use the `~/target/<name>` topic for live target updates.
> For stiffness/damping changes to take effect, remove and re-add the spring.

### Watch which springs are active

```bash
ros2 topic echo /virtual_spring_node/springs_updated
```

Publishes a JSON array of spring names whenever a spring is added or removed.
Transient-local, so echoing it after the fact still immediately shows the
current list rather than waiting for the next add/remove.

### Manually send a torque command (testing)

These bypass `virtual_spring_node` entirely — no gravity comp, no
collision checking, no fail-safe. Only use them with the arm in a
supported/spotted position.

#### UR3e

```bash
# Send zeros to all joints (safe stop -- UR3e's own controller still
# provides gravity comp underneath, so zero here just means "no extra force")
ros2 topic pub --once /forward_effort_controller/commands \
    std_msgs/msg/Float64MultiArray "{data: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]}"

# Move shoulder lift only
ros2 topic pub --once /forward_effort_controller/commands \
    std_msgs/msg/Float64MultiArray "{data: [0.0, -2.0, 0.0, 0.0, 0.0, 0.0]}"
```

#### Kinova Gen3

```bash
# gen3_torque_control must be ENABLED (see "Torque control enable /
# disable" above) for this to have any effect.
#
# ⚠️ Zero here is NOT a safe stop like it is on the UR3e -- gen3_torque_control
# has no hardware gravity comp, so zero torques let the arm fall. To actually
# stop safely, disable torque control instead:
#   ros2 service call /gen3_torque_control/enable std_srvs/srv/SetBool "{data: false}"
ros2 topic pub --once /kinova/joint_torque_command \
    std_msgs/msg/Float64MultiArray "{data: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]}"
```

### springs.yaml structure

UR3e example:

```yaml
/**:
  ros__parameters:
    spring_names: ['tip_spring', 'elbow_spring']
    springs:
      tip_spring:
        link_name:    "ur3e_tool0"
        local_point:  [0.0, 0.0, 0.0]
        target:       [-0.3, 0.2, 0.45]
        stiffness:    55.2
        damping:      0.0
        rest_length:  0.0
        inner_radius: 0.0
        outer_radius: 0.0
      elbow_spring:
        link_name:    "ur3e_forearm_link"
        local_point:  [0.0, 0.0, 0.1]
        target:       [0.1, 0.0, 0.3]
        stiffness:    30.0
        damping:      1.0
        rest_length:  0.0
        inner_radius: 0.0
        outer_radius: 0.0
```

Gen3 example (`gen3_springs.yaml`):

```yaml
/**:
  ros__parameters:
    spring_names:
      - tip_spring
    springs:
      tip_spring:
        link_name:    "bracelet_link"   # wrist/end-effector link on Gen3 7-DOF
        local_point:  [0.0, 0.0, 0.1]   # attachment point in link-local frame (m)
        target:       [0.5, 0.0, 0.5]   # target position in world frame (m)
        stiffness:    50.0              # N/m (start low for safety)
        damping:      5.0               # N·s/m
        rest_length:  0.0               # m (0 = zero-length spring)
        inner_radius: 0.0
        outer_radius: 0.0
```

See [Kinova Gen3 launch](#kinova-gen3-via-gen3_torque_control-node) above
for the full list of valid Gen3 spring link names, including gripper links.

**`inner_radius`/`outer_radius`:** these define a dead zone plus an
optional ramp, based on distance from the attachment point to the target
(`extension`), not on `rest_length`:
- `extension <= inner_radius` -- dead zone, force is 0.
- `inner_radius < extension <= outer_radius` (only if `outer_radius >
  inner_radius`) -- force ramps in, but *quadratically* in
  `(extension - inner_radius)`, not linearly.
- beyond that -- plain Hooke's law, `stiffness * (extension - rest_length)`,
  unbounded (no max-force clamp exists).

For a spring that does nothing inside radius `R` and pulls once the target
leaves it, set `inner_radius: R` (not `outer_radius`) -- `outer_radius`
only controls how far the ramp extends, not the dead-zone size. Also set
`rest_length: R` (i.e. `rest_length == inner_radius`) so the force is
continuous at the zone boundary instead of jumping by `stiffness * R` the
instant the target exits the dead zone.
#### Generating study-condition YAML from participant measurements

For the ergonomics study, `springcontroller_ui`'s "Study workspace
calibration" panel turns two measurements (seated eye height, elbow-to-
fingertip arm length) into `condition1.yaml` (a dead-zone `VirtualSpring`
sized from those measurements) and `condition2.yaml` (the same spring plus
a gaze `PoseSpring`), rather than hand-authoring them. Workflow:
"Preview workspace center" computes a candidate and places it as a live,
always-on `workspace_demo` spring so the experimenter can enable torque
control and push the arm / retarget it (via the existing spring-list
controls above) before approving; "Finalize study conditions" then writes
both YAML files from wherever `workspace_demo` currently sits and removes
it. Files land under `<data directory>/<participant ID>/` (default
`~/gen3_study_data`, not the git-tracked `config/` directory, since this is
per-participant data), alongside a shared `measurements.csv` logging every
session's raw inputs and derived spring parameters for later comparison
against robot/rosbag data. See `springcontroller_ui/springcontroller_ui/
study_workspace_config.py` for the underlying geometry.

#### Adding a joint spring (e.g. Gen3 wrist)

`joint_7`'s axis runs through `end_effector_link`, so a Cartesian spring
attached there supplies exactly zero restoring torque for that joint's own
rotation -- add a `joint_springs` block to the same config file to give it
one:

```yaml
/**:
  ros__parameters:
    spring_names: [tip_spring]
    springs:
      tip_spring:
        # ... as above ...
    joint_spring_names: [wrist_center]
    joint_springs:
      wrist_center:
        joint_name: "joint_7"
        stiffness:  2.0   # N*m/rad -- start low
        damping:    0.3   # N*m*s/rad
        # target_angle omitted -> defaults to joint_7's current angle at load
```

### ur3e_relay.yaml structure

`ur3e_spring.launch.py` sets these same values inline (`UR3E_JOINT_ORDER`,
`torque_topic`, `command_topic`), so you don't need this file for normal
use. It's kept for running `torque_relay` standalone, outside the launch
file:

```bash
ros2 run springcontroller torque_relay \
    --ros-args --params-file /path/to/ur3e_relay.yaml
```

```yaml
torque_relay:
  ros__parameters:
    command_topic: "/forward_effort_controller/commands"
    torque_topic:  "/virtual_spring/joint_torques"
    joint_order:
      - ur3e_shoulder_pan_joint
      - ur3e_shoulder_lift_joint
      - ur3e_elbow_joint
      - ur3e_wrist_1_joint
      - ur3e_wrist_2_joint
      - ur3e_wrist_3_joint
```

### Gen3 torque_relay configuration

Same story as the UR3e above: `gen3_spring.launch.py` sets `torque_relay`'s
parameters inline (`GEN3_JOINT_ORDER`, `torque_topic`, `command_topic`), so
there's nothing extra to pass on the command line for normal use. If you
need to run `torque_relay` standalone for Gen3 instead of through the
launch file:

```bash
ros2 run springcontroller torque_relay --ros-args \
    -p joint_order:="[joint_1, joint_2, joint_3, joint_4, joint_5, joint_6, joint_7]" \
    -p torque_topic:="/virtual_spring_node/joint_torques" \
    -p command_topic:="/kinova/joint_torque_command"
```
