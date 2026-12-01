# impedance_id: run-the-tests procedure

Checklist only. The why, and what each number means, is in [README.md](README.md).
Written for `main`, which does **not** publish `/virtual_spring_node/spring_states`, so the
test spring's K and D go into the CSV by hand.

## Every arm, every session

**Bring**
- [ ] Digital force gauge with a hook, and peak-hold (shows the maximum since reset) and live modes.
  Not needed on the UR3e or with the camera spring balance, which record the force themselves.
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
   this step's switch or after switching back (`ros_spring` first):
   ```
   python3 ~/workspace/src/springcontroller/analysis/impedance_id/move_to_test_pose.py test_pose_1
   ```
   - It prints the move (now / saved / target per joint, and how long) and asks before moving;
     `--dry-run` only prints. Paced at 0.3 rad/s on the joint with the furthest to go
     (`--max-vel`), at least 4 s.
   - Wrist 3 turns without limit, so it's saved as its angle closest to 0 and goes to the
     equivalent nearest where it is now (whole turns kept, never unwound). The other joints go
     to their saved angles.
   - No collision check: hand on the E-stop, watch the whole move. The pendant's speed slider
     scales it.
   - The robot must be fully on: mode **RUNNING** (powered, brakes released), not IDLE, and the
     pendant in Remote Control. In IDLE the goal is accepted but nothing moves, and wrist 3 can
     report a meaningless angle (2026-12-01: 2973.7 rad until powered on, then ~14.35 again).
     Power on **before** starting the driver: started while IDLE, the driver's program never runs
     on the robot, and every move hangs (speed scaling 0) until
     `ros2 service call /io_and_status_controller/resend_robot_program std_srvs/srv/Trigger`.
     The script checks the mode and speed scaling and refuses otherwise; in torque mode it prints
     the switch-back command. (Sending a goal by hand in torque mode gets
     `Can't accept new action goals. Controller is not running.`; a move a joint can't keep up
     with aborts with `State tolerances failed`.)

   Then hand the arm to the springs:
   ```
   ros2 control switch_controllers --activate forward_effort_controller \
       --deactivate scaled_joint_trajectory_controller
   ```
   Back to position hold: the same command with the two controllers swapped.
5. Record by hand (the launch doesn't):
   ```
   ros2 bag record /joint_states /force_torque_sensor_broadcaster/wrench \
       /virtual_spring/joint_torques /impedance_id/label /rosout \
       /spring_balance/wrench   # harmless if the spring balance isn't running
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

## Labeling each test

Before each test, put a label in the bag so `overview` knows what it was.

**Use a spare terminal** (not the driver, springs or bag recorder ones), `ros_spring` first.
The `label` shortcut is in `~/.bashrc` on the UR3e machine, so every new terminal has it
(check: `type label`). Elsewhere, paste this once per terminal; it's split over lines on
purpose, since a long one-liner can get broken by wrapping when copied:
```
label() {
  ros2 topic pub --once -w 1 /impedance_id/label std_msgs/msg/String \
    "{data: '$*'}"
}
```
If `label start` prints `data=''` and then `{data: 'start'}: command not found`, the definition got
split in the wrong place: paste it again. Without the shortcut, the same thing in full:
`ros2 topic pub --once -w 1 /impedance_id/label std_msgs/msg/String "{data: 'drift +x'}"`.

**Before each test,** type `label` and what you're about to do, wait for the prompt to come back
(about a second: `-w 1` waits until the bag recorder has it), then do the test. Send it once the
arm is at the pose; during the hold before letting go is fine. A session at one pose:
```
label drift +x            # then: let go, let it drift, catch it
label drift +x            # repeat
label drift +x
label breakaway +x        # then: pull slowly until it moves
label breakaway +x
label breakaway +x
label breakaway -x        # other direction
...
label pull 3N +x          # then: hold 3 N steady while it moves
label pull 5N +x
label pull 8N +x
label oscillation K80 D0  # with an 80 N/m test spring on
label stability K80 D0
label stability K112 D0
```

- **First word = the test**: `drift`, `breakaway`, `pull`, `oscillation` or `stability`
  (`label breakaway`, `ros2 topic pub` with "label breakaway": both work).
- **`5N`, `K80`, `D2`** anywhere in it fill `force_n`, `k_test`, `d_test`. A direction (`+x`, `-y`,
  `negative y`; UR3e: the pendant's Base frame) is used when the arm doesn't move. Anything else
  is fine too; the whole label goes in `notes`.
- **Send it before the test.** Labels containing `done` (end markers) are ignored, so
  `label breakaway done` after a test is harmless, but a test labeled only afterwards gets no label.
- `overview` gives each motion burst the label sent before (or during) it, if the burst starts
  within 15 s. Bursts with no new label, like moving back to the pose, come out with a blank
  `test`: delete those rows.
- **A labeled test where the arm doesn't move** (a drift that stays put, a breakaway that never
  breaks free) still gets a row, marked `[no motion]`, from its label to the next one. For a
  breakaway, `summary` then reports `Fs_above_N`: Fs is above the largest force you applied.
- A gauge reading you only know afterwards (breakaway peak, the pull force you actually held)
  can't go in a label sent before the test: put it in the CSV's `force_n`. With the spring
  balance or the UR3e wrist sensor recorded, skip it.

## Physical setup: cord and gauge

The gauge (or spring balance) stays in your hand, between your hand and a cord tied to the arm. It
reads the cord tension, which is the force on the arm, along the cord's line:

```
 arm ── cord loop around gripper body ──── 0.5–1 m cord ──── [hook | gauge] ── your hand
```

**Not in the gripper.** Clamped in the gripper, the gauge (~0.3–0.5 kg digital, ~0.1 kg balance)
becomes part of the arm: it adds to the mass M these tests measure, its weight is an extra bias
force, and on the UR3e the wrist sensor weighs it. Its display also moves with the arm. The cord
weighs almost nothing.

**Attaching the cord**
- Girth hitch (loop through itself) around the **gripper body, just past the flange**, not the
  fingertips. The analysis measures the flange (UR3e `tool0`, Gen3 `end_effector_link`, Gen2
  `j2s7s300_ee_link`); pulling 10–15 cm further out also twists the free wrist joints.
- Small loop at the other end for the gauge's (or balance's) hook.
- 0.5–1 m long: your hand wandering 5 cm sideways then turns the pull only ~3°.

**Pulling**
- Cord **level** and right over the taped axis line: a slope adds to or fights gravity.
- A cord only pulls. For `-x`, stand on the other side, or tie a second cord to the far side of the
  gripper body. Vertical: pull down from below; up needs the cord over a fixed hook or bar above.

**Drift and oscillation (no force)**
- Cord **slack**: unhook the gauge and let the cord hang or tuck it so it can't snag or drag.
- Oscillation: push the tip to the tape mark with your hand on the gripper body, hold 1 s, then open
  your hand and pull it straight away.

**Analog spring balance**
- Zero (tare) it held **horizontal**, the way you'll pull: it's calibrated hanging, and lying flat
  its own spring and hook shift the zero.
- Camera where it sees the balance through the whole pull (it moves 5–10 cm with your hand).
- Without the camera you can't catch the breakaway peak by eye: use a digital gauge on peak-hold
  for breakaway, or do breakaway on the UR3e.

**Digital gauge:** peak-hold for breakaway (reset between tries), live for pulls.

## Session order

At each test pose, one axis at a time (cord along a taped axis line):

| # | Springs | Label, then do | Repeats |
|---|---|---|---|
| 1 | none | `label drift +x`: hold the tip still 1 s, open your hand away, let it drift 2–4 s, catch it | 3 |
| 2 | none | `label breakaway +x`: raise the pull slowly over ~3 s until it moves; stop. Digital gauge only: set it to peak-hold, so it keeps showing the maximum after the arm slips, write that down, and reset it before the next try | 3, then 3 with `-x` |
| 3 | none | `label pull 3N +x`: hold that force steady ~1 s (digital gauge: live reading, to watch while you hold) while the tip moves 5–10 cm; let go. Then `pull 5N`, `pull 8N` | 1 per force, both directions if you can |
| 4 | one tip spring, 50–100 N/m, D = 0 (restart the spring launch with the test-spring YAML) | `label oscillation K80 D0`: push the tip ~3 cm to the tape mark, hold 1 s, let go cleanly, hands off 3 s | 3 |
| 5 | one tip spring, sweep K ×1.4 per step at a few D | `label stability K80 D0`: as oscillation, ~2 cm push. Next `K112`, `K157`, … | 1 per (K, D); stop a D row at the first buzz or swing that doesn't die out |

**Every test:** start from the test pose; end with ~1 s hands-off (on the UR3e this also zeros the
wrist sensor). Poses are grouped by joint angles within ~0.15 rad.

**While doing them, watch:**
- the gauge, not the arm, when holding a pull steady (a slow walk-back works better than arm strength)
- motion stays a few cm and along one taped axis, cord level with the tip
- letting go means opening your hand and moving it away, not pushing off
- any buzz or growing swing: torque off / e-stop, then stop that D row
- write down anything odd with its label (the label text ends up in `notes`)

## After the session

1. Stop the bag (Ctrl-C) and note its path.
2. `python3 analysis/impedance_id/impedance_id.py overview BAG --robot gen3|gen2|ur3e --out impedance_results`
   - It will say there's no `spring_states`. Expected on `main`.
3. Check the CSV: labeled rows already have `test` (and `force_n`/`k_test`/`d_test` from the label).
   Delete rows with a blank `test` that aren't tests (moves back to the pose); check `start`/`end`
   against the plot (labels show as green dashed lines); add gauge readings to `force_n` for
   Gen2/Gen3 breakaway/pull (unless the spring balance was recorded); **every oscillation/stability
   row needs `k_test` and `d_test`** (from its label, or type them).
4. `python3 analysis/impedance_id/impedance_id.py fit impedance_results/BAG_segments.csv --out impedance_results`
   (UR3e: the default wrench sign/frame are right, see step 6). **Look at the plots.**
5. `python3 analysis/impedance_id/impedance_id.py summary impedance_results/results.csv`
