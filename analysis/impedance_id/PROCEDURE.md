# impedance_id: run-the-tests procedure

Checklist only. The why, and what each number means, is in [README.md](README.md).
Written for `main`, which does **not** publish `/virtual_spring_node/spring_states`, so the
test spring's K and D go into the CSV by hand.

## Every arm, every session

**Bring**
- [ ] Force gauge (peak-hold + live, hook). Not needed on the UR3e.
- [ ] Or instead of the gauge: the analog spring balance in the cord, plus a webcam watching it
  (records the force in the bag, so nothing to write down). Calibrated once, in N:
  `ros2 run springcontroller spring_balance_calibrate --full-scale <N> --units N`
- [ ] ~1 m non-stretch cord with a loop
- [ ] Hook weights 0.5 / 1 / 2 kg
- [ ] Painter's tape (base x/y/z lines and ±3 cm marks under each test pose)
- [ ] Notebook for gauge readings and test-spring K/D
- [ ] Optional: phone on video

**Set up**
- [ ] Workspace sourced and `~/.springcontroller_venv` active in every terminal that runs a Python node
  or the analysis (not needed for the UR driver itself):
  - UR3e machine (ur3e-hub): `ros_spring` (alias in `~/.bashrc`; activates the venv and puts it on
    `PYTHONPATH`, which ROS's `/usr/bin/python3` nodes need). Without it, `virtual_spring_node` dies on
    import (no pinocchio, or `~/.local`'s NumPy 2.2.6 breaking matplotlib).
  - Gen2/Gen3 machine: `source ~/.springcontroller_venv/bin/activate`
- [ ] E-stop / torque-disable within reach
- [ ] Arm at the test pose ([test_poses.yaml](test_poses.yaml); type its name in the CSV's `pose`
  column); tape marks under the tip
- [ ] Cord loop on the gripper body near the tool point

**Springs**
- Drift, breakaway, pull: **no springs**. Gravity comp stays in its normal mode.
- Oscillation, stability: **one** tip position spring. On `main` the easy way is a springs YAML
  with `target` left out, so the anchor is the tip position when the spring node starts.
  Restart the spring launch at the pose with this file; one restart per (K, D):

  ```yaml
  /**:
    ros__parameters:
      spring_names: [test_spring]
      springs:
        test_spring:
          link_name:   "<tip link, see each arm>"
          local_point: [0.0, 0.0, 0.0]
          stiffness:   80.0     # K, N/m  -> write it down for k_test
          damping:     0.0      # D, N·s/m -> write it down for d_test
          rest_length: 0.0
  ```

## Spring balance (optional, any arm)

On the machine that records the bag (same clock), `ros_spring` first on the UR3e machine:
```
ros2 launch springcontroller spring_balance.launch.py
```
It has to land in the **same bag** as the joint states. Gen2/Gen3: the spring launches already
record `/spring_balance/wrench`. UR3e: add it to the `ros2 bag record` line (step 5 below).
- Watch: no `Pointer not found` warnings while pulling (camera's view of the scale clear);
  `ros2 topic echo /spring_balance/force` reads ~0 with the cord slack.
- With it in the bag, skip the gauge notes: breakaway and pull forces are read from it.
- First use: on the UR3e, with the wrist sensor in the same bag. `summary` prints balance vs.
  sensor; trust it on the Gen2/Gen3 once that says `yes`.

## Gen3

**Start**
1. Terminal 1 (`ROS_LOCALHOST_ONLY=1` must be set in this shell):
   ```
   ros2 run gen3_torque_control gen3_torque_node --ros-args -r joint_states:=/kinova/joint_states_lowlevel
   ```
2. Terminal 2: spring controller with no springs. It records a bag to `~/gen3_bags` automatically.
   ```
   ros2 launch springcontroller gen3_spring.launch.py \
       config:=$(ros2 pkg prefix springcontroller)/share/springcontroller/config/gen3_springs_none.yaml
   ```
   - The launch's default `urdf_path`/`config` point at `/home/katallen/sandbox/...`. On another
     machine, pass `urdf_path:=` too.
   - Gravity comp is on by default (`add_gravity_compensation:=true`). Leave it.
3. Enable torque:
   ```
   ros2 service call /gen3_torque_control/enable std_srvs/srv/SetBool "{data: true}"
   ```
4. Oscillation/stability: restart step 2 with the test-spring YAML, `link_name: "end_effector_link"`.
   Or use the study control panel's spring panel at the current position.

**Watch**
- `ros2 topic echo /virtual_spring_node/safety_status` reads `SAFE`
- The `ros2 bag record` output in terminal 2 is running
- Gauge reading after every breakaway/pull, into the notebook (not with the spring balance)

## Gen2

**Start**
1. Spring controller plus bridge, no springs (default config is `gen2_springs_none.yaml`).
   It records a bag to `~/gen2_bags` automatically.
   ```
   ros2 launch springcontroller gen2_spring.launch.py start_bridge:=true
   ```
   - The launch's paths (`REPO`, venv python) are hardcoded to `/home/katallen/sandbox/...`.
     Run it on that machine, or pass `urdf_path:=`, `srdf_path:=` and `config:=`.
   - Gravity comp is the Gen2 firmware's (`add_gravity_compensation` stays `false`). Leave it.
2. Enable torque:
   ```
   ros2 service call /gen2_torque_control/enable std_srvs/srv/SetBool "{data: true}"
   ```
3. Oscillation/stability: restart step 1 with the test-spring YAML, `link_name: "j2s7s300_ee_link"`.
   `gen2_tip_hold.launch.py` is the same thing at K = 10, D = 0.

**Watch**
- `/virtual_spring_node/safety_status` reads `SAFE`
- The bag recorder is running
- Gauge reading after every breakaway/pull, into the notebook (not with the spring balance)

## UR3e

**Start**
1. **Second person present.**
2. Pendant: **Remote Control** mode (the launch runs headless, so no External Control program).
   Payload set to the Hand-E so the UR's own gravity comp includes it.
   Then start the UR driver with the cell model (UR3e + Hand-E, `ur3e_` prefix; robot IP defaults to
   130.64.17.95; this arm's kinematics calibration, `config/my_robot_calibration.yaml`, by default):
   ```
   ros2 launch ceeorobot_description start_robot.launch.py
   ```
   - The log should say `Calibration checked successfully` and `System successfully started!`.
   - Repeated `Socket is read-only when the robot is in local (Teach pendant) control` warnings mean
     the pendant isn't in Remote Control yet. Controllers still load, but the arm won't take commands.
   - The Hand-E is in the model as geometry only (its ros2_control entry is a mock), so no gripper
     hardware errors are expected. The same launch starts `hande_gripper_node` (`include_gripper:=false`
     to skip it). Close: `ros2 service call /hande_gripper/gripper_command std_srvs/srv/SetBool "{data: true}"`
     (`false` opens; the first command after power-up activates the gripper, which moves the jaws).
   - The controllers take a few seconds after startup. Then `ros2 control list_controllers` should
     show `scaled_joint_trajectory_controller` active and `forward_effort_controller` inactive.
3. Spring controller with no springs (hardware does gravity comp):
   ```
   ros2 launch springcontroller ur3e_spring.launch.py \
       config:=$(ros2 pkg prefix springcontroller)/share/springcontroller/config/gen3_springs_none.yaml
   ```
   (`gen3_springs_none.yaml` is just `spring_names: [""]`. Nothing in it is Gen3-specific.)
4. Move to the test pose (poses: [test_poses.yaml](test_poses.yaml)), in position hold, i.e. before
   this step's switch or after switching back. `test_pose_1`, over 10 s:
   ```
   ros2 action send_goal /scaled_joint_trajectory_controller/follow_joint_trajectory \
       control_msgs/action/FollowJointTrajectory "{trajectory: {
         joint_names: [ur3e_shoulder_pan_joint, ur3e_shoulder_lift_joint, ur3e_elbow_joint,
                       ur3e_wrist_1_joint, ur3e_wrist_2_joint, ur3e_wrist_3_joint],
         points: [{positions: [-1.4330, -1.8534, 2.0664, 4.0170, -1.5315, 14.3528],
                   time_from_start: {sec: 10}}]}}"
   ```
   - No collision check: hand on the E-stop, watch the whole move. The pendant's speed slider
     scales it.
   - Wrist 3 goes to that exact angle (14.35 rad, wound ~2 turns). If it's been unwound since,
     it spins the difference: check `ros2 topic echo --once /joint_states` first.
   - Needs the pendant in Remote Control and `scaled_joint_trajectory_controller` active.

   Then hand the arm to the springs:
   ```
   ros2 control switch_controllers --activate forward_effort_controller \
       --deactivate scaled_joint_trajectory_controller
   ```
   Back to position hold: the same command with the two controllers swapped.
5. Record by hand (the launch doesn't):
   ```
   ros2 bag record /joint_states /force_torque_sensor_broadcaster/wrench \
       /virtual_spring/joint_torques /rosout   # + /spring_balance/wrench if it's running
   ```
6. Once per session, arm still and nothing touching the tool (**no spring balance, cord or weight
   on the gripper**, or its weight gets zeroed out of every reading): zero the wrist sensor
   (unzeroed it can read ~20 N with nothing on it). Zero with the tool roughly in the orientation
   you'll test in, and re-zero now and then in a long session (it drifts with temperature):
   ```
   ros2 service call /io_and_status_controller/zero_ftsensor std_srvs/srv/Trigger
   ```
   `/force_torque_sensor_broadcaster/wrench` should then read ~0, and a pull should read positive
   along the direction you pull (frame `ur3e_tool0_controller`). That's the analysis's default
   (`--wrench-frame tool`, `--wrench-sign 1`), checked 2026-11-30 with the tool pointing down.
7. Oscillation/stability: restart step 3 with the test-spring YAML, `link_name: "ur3e_tool0"`.
   The spring node loads the driver's `/robot_description`, where the flange is `ur3e_tool0`
   (`robotiq_hande_end` is the fingertip). `tool0_controller` is only in the flat URDF and won't attach.

**Watch**
- `/virtual_spring_node/safety_status` reads `SAFE`
- The wrench topic is publishing (`ros2 topic hz /force_torque_sensor_broadcaster/wrench`)
- The arm doesn't slump when the controllers switch (if it sags, check the pendant payload)
- No gauge needed. The wrist sensor records force.

## Each test

**Before each one:** move the arm back to the test pose. Poses are grouped by joint angles
within ~0.15 rad. **After each one:** ~1 s hands-off (on the UR3e this also zeros the wrist sensor).

| Test | Springs | Do | Repeats | Write down |
|---|---|---|---|---|
| `drift` | none | hold the tip still 1 s, open your hand away, let it drift 2–4 s, catch it | 3 | — |
| `breakaway` | none | gauge on peak-hold; cord along a taped axis; raise the pull slowly over ~3 s until it moves; stop | 3 each direction | peak (Gen2/Gen3) |
| `pull` | none | gauge on live; hold a steady 3, then 5, then 8 N for ~1 s while the tip moves 5–10 cm; let go | 1 per force, both directions if you can | force held (Gen2/Gen3) |
| `oscillation` | one tip spring, 50–100 N/m, D = 0 | push the tip ~3 cm to the tape mark, hold 1 s, let go cleanly, hands off 3 s | 3 | K, D |
| `stability` | one tip spring, sweep K ×1.4 per step at a few D | as oscillation with a ~2 cm push | 1 per (K, D); stop a D row at the first buzz or swing that doesn't die out | K, D, stable or not |

**While doing them, watch:**
- the gauge, not the arm, when holding a pull steady (a slow walk-back works better than arm strength)
- motion stays a few cm and along one taped axis, cord level with the tip
- letting go means opening your hand and moving it away, not pushing off
- any buzz or growing swing: torque off / e-stop, then stop that D row

## After the session

1. Stop the bag (Ctrl-C) and note its path.
2. `python3 analysis/impedance_id/impedance_id.py overview BAG --robot gen3|gen2|ur3e --out impedance_results`
   - It will say there's no `spring_states`. Expected on `main`.
3. Fill in the CSV: `test` on every row; check `start`/`end` against the plot; delete non-test rows;
   `force_n` for Gen2/Gen3 breakaway/pull (unless the spring balance was recorded);
   **`k_test` and `d_test` for every oscillation/stability row**.
4. `python3 analysis/impedance_id/impedance_id.py fit impedance_results/BAG_segments.csv --out impedance_results`
   (UR3e: add `--wrench-sign -1` / `--wrench-frame base` if step 6 above said so). **Look at the plots.**
5. `python3 analysis/impedance_id/impedance_id.py summary impedance_results/results.csv`
