# Hardware test procedure: step test + pick and place (Gen2, trajectory spring)

Step-by-step procedure for the two arm tests of the trajectory spring
(1: gain-ladder step test, 2: pick and place at the launch-default gains),
so runs are consistent and comparable with the stability model
([gen2_stability_analysis.md](gen2_stability_analysis.md)). Details of the
tools: [torque-mode-trajectory-following.md](../torque-mode-trajectory-following.md).

## What stays the same every run

- **Start pose** `START` (rad), the 2026-11-23 pick-and-place start; the
  stability model was run here, so results compare directly:
  `[2.9416, 2.3013, 4.9869, 3.6124, 7.5372, 1.3461, 5.9852]`
- Arm cool (all actuators < ~35 °C), torque sensors zeroed at candle the same session.
- Launch defaults (gains 60 / 5, rot 6 / 0.1), no config override; one
  launch per test so each bag holds one test.
- Same object for pick and place, mass weighed on a scale and passed with `--object-mass`.
- Fill in the log table at the end for every run.

## 0. Session setup (once per session)

Terminal A (launch), terminal B (commands), both:
```
source ~/sandbox/install/setup.bash
cd ~/sandbox/src/springcontroller
```
1. Pull and rebuild if anything changed:
   ```
   cd ~/sandbox && colcon build --packages-select gen2_torque_control springcontroller_interfaces springcontroller && cd -
   ```
2. A: `ros2 launch springcontroller gen2_spring.launch.py start_bridge:=true`
   Check the log: "Gen2 torque control node ready", "VirtualSpringNode ready",
   "trajectory_spring: FollowAnchorPath on ...". Note the bag folder name.
3. B: check temperatures (`actuator_temp_c` in the JSON):
   `ros2 topic echo --once -f /gen2_torque_control/diagnostics`
   (-f makes it full length)
   If any is above ~35 °C, stop and let it cool.
4. B: candle and zero (torque disabled):
   ```
   ros2 topic pub --once /gen2_torque_control/move_to_joint_angles std_msgs/msg/Float64MultiArray "{data: [3.14159, 3.14159, 3.14159, 3.14159, 3.14159, 3.14159, 3.14159]}"
   # wait until it stops
   ros2 service call /gen2_torque_control/zero_torque_sensors std_srvs/srv/Trigger
   ```

## Moving to START and enabling (before each test)

```
ros2 service call /gen2_torque_control/enable std_srvs/srv/SetBool "{data: false}"   # if enabled
ros2 topic pub --once /gen2_torque_control/move_to_joint_angles std_msgs/msg/Float64MultiArray "{data: [2.9416, 2.3013, 4.9869, 3.6124, 7.5372, 1.3461, 5.9852]}"
# watch the first time: confirm it's clear of the table; wait until it stops
ros2 service call /gen2_torque_control/enable std_srvs/srv/SetBool "{data: true}"
```
Expect "Torque control ENABLED (... sensor vs gravity estimate at enable:
largest < 2 N*m ...)". Hand near the arm for the first 2 s; it should stay put.
If it sags or drops out, disable, note it, and don't continue.

## Test 1: step test

Hand on the E-STOP. B:
1. Gentle pass:
   ```
   ~/.springcontroller_venv/bin/python springcontroller/tools/stability_step_test.py --ladder 60:5,80:5 --axes z --force 6
   ```
   Press Enter at each level. Expected: small overshoot, ringing < 1 mm, no trip.
2. If the gentle pass was clean: return to START (section above), then the full ladder:
   ```
   ~/.springcontroller_venv/bin/python springcontroller/tools/stability_step_test.py --force 6
   ```
   (default ladder 60:5, 80:5, 100:5, 100:10, 150:5; steps of 6 N / stiffness
   in x, y, z: 100 mm at 60 N/m, 60 mm at 100, 40 mm at 150. Fixed 1.5 cm
   steps don't work: 0.9 N at 60 N/m is under the ~5 N breakaway friction).
   Levels the model calls unstable at START are skipped; don't override on the first runs.
3. Stop rules: the script stops itself on a watchdog trip or aborted goal.
   Press E-STOP for any visible shaking it hasn't caught; note the level.
4. Record: the results JSON path it prints (`~/gen2_bags/step_test_<time>.json`)
   and the summary table.
5. Ctrl-C the launch (A) to close the bag before analysis.

## Test 2: pick and place

Fresh launch (A) for its own bag, START and enable as above.
1. First run (teaches the positions):
   ```
   ~/.springcontroller_venv/bin/python springcontroller/tools/pick_place_test.py --object-mass <kg>
   ```
   Activate the gripper if asked. While teaching, the springs are off; hold the arm.
   Copy the `--pick X Y Z --place X Y Z` line it prints into the log.
2. Repeats (same spots, no teaching): return to START, re-enable, put the
   object back on the pick spot, then:
   ```
   ~/.springcontroller_venv/bin/python springcontroller/tools/pick_place_test.py --object-mass <kg> --pick X Y Z --place X Y Z
   ```
   Do 3 runs.
3. Stop rules: Ctrl-C (keeps the grip, springs hold) for anything odd;
   E-STOP for shaking. If the payload was on when stopped:
   `ros2 service call /virtual_spring_node/set_payload springcontroller_interfaces/srv/SetPayload "{mass_kg: 0.0}"`
4. Ctrl-C the launch to close the bag.

## Test 3: joint friction compensation (60/5 only)

Fresh launch, START and enable as above; hand on the E-STOP. Compensation
is off by default; keep stiffness ≤ 100 N/m with it on (see the
torque-mode doc).
1. Baseline, compensation off:
   ```
   ~/.springcontroller_venv/bin/python springcontroller/tools/stability_step_test.py --ladder 60:5 --force 6
   ```
2. Turn it on at a low scale, push the arm gently by hand: it should feel
   lighter, not move on its own. If it drifts or buzzes, turn it off.
   ```
   ros2 param set /virtual_spring_node friction_compensation.scale 0.3
   ros2 param set /virtual_spring_node friction_compensation.enabled true
   ```
3. Same step test at scale 0.3, then 0.6 (`ros2 param set ... scale 0.6`),
   returning to START between runs. Compare travel % and rest error with the
   baseline; watch for ringing and watchdog trips.
4. If 0.6 is clean: pick and place with compensation on.
5. Turn it off: `ros2 param set /virtual_spring_node friction_compensation.enabled false`.

## After the session

```
~/.springcontroller_venv/bin/python springcontroller/tools/bag_replay.py ~/gen2_bags/<bag>
```
Send Claude the bag names and step-test JSON paths for the analysis (compare
ringing frequency with the model's ~3.7 Hz; refine delay and friction).

## Log (one row per run)

| date/time | test | bag | max actuator °C at start | ladder / object mass | result (trip? level? reached/gripped?) | notes |
|---|---|---|---|---|---|---|
| 2026-12-01 15:16 | step test, first try (fixed 1.5 cm steps, default ladder) | `rosbag2_2026_12_01-15_00_50` | j2 38.9 (others ≤ 31.1) | 60:5 only | Stopped at 60/5 +y: anchor speed check refused the move (script bug, fixed in `1156a08`). Gripper moved ~1 mm per 15 mm step. | `step_test_2026_12_01-15_16_48.json`. 0.9 N spring pull < ~5 N breakaway → steps now sized by force. |
| 2026-12-01 15:29 | step test, gentle (`--ladder 60:5,80:5 --axes z --force 6`) | `rosbag2_2026_12_01-15_28_29` | j2 41.4 (others ≤ 30.8) | 60:5 (100 mm), 80:5 (75 mm) | Clean: no watchdog trip, no ringing, settled ≤ 0.01 s after the anchor stopped. Up: rests 31.4 / 21.5 mm short; down: 6.6 / 5.5 mm past (overshoot 8.5 / 9 %). | `step_test_2026_12_01-15_30_02.json`. Friction while moving ≈ 1.1 N; gravity comp ≈ 0.7 N short (down) at START. j2 above the 35 °C rule. |
| 2026-12-01 15:37 | step test, full ladder (`--force 6`, x y z) | `rosbag2_2026_12_01-15_33_07` | j2 42.8 (others ≤ 30.6) | 60:5, 80:5, 100:5, 100:10, 150:5 (100 / 75 / 60 / 60 / 40 mm) | All stable: no watchdog trip, no ringing (≤ 0.1 mm), settled ≤ 0.08 s. Overshoot ≤ 10 % up to 100 N/m, 22 % at 150/5 (z down). Model called every level stable here. | `step_test_2026_12_01-15_37_15.json`. Spring force left at rest is about constant across stiffness (Coulomb friction): +x 2.1–3.3 N, −x 1.3–1.7, +y ≈ 0.9–1.0, −y ≈ 0.45, up 1.1–2.0, down −0.25 to −0.8 (past). Run with the script before `c00e4e2`: "short" on back moves with overshoot means past. |
