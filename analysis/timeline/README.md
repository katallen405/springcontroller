# Study timeline tools

Scripts that turn the de-identified study rosbags and the video-coded times into
per-participant event timelines, and check the study procedure against them.

All of them read and write the de-identified data folder, set with `CQHRI_DATA`
(default `~/Dropbox/Research/CQHRI/deidentified_study_data`). CSV reports go to
`$CQHRI_DATA/timeline_tools/`. Scripts that read bags need ROS 2:
`source /opt/ros/kilted/setup.bash`.

| Script | What it does |
|---|---|
| `strip_video_from_bags.py` | Copies the study bags without camera/audio topics into `$CQHRI_DATA/rosbags_novideo/`. |
| `build_bag_timeline.py` | Builds `$CQHRI_DATA/timelines/p*_timeline.csv` from the stripped bags (resets, torque on/off, gripper, faults, spring auto-disables, fail-safes, button and torque-mode motion). Overwrites the timelines. |
| `add_video_events.py` | Adds every time in `video_coded_times.csv` to the timelines as `video: …` rows, with joint angles from the bag and the distance from the start pose. Rerun after `build_bag_timeline.py`. |
| `procedure_summary.py` | Writes `not_reset.csv`, `researcher_adjustments.csv`, `start_deviation_no_assist.csv`, `procedure_anomalies.csv` and `coding_issues.csv`. |
| `reset_check_from_timeline.py` | Side-1 reset check from the timelines and the logged adjustment times. |
| `timing_check.py` | Flags logged adjustment/trial times that disagree with the event logs and timelines. |
| `compare_video_to_timeline.py` | Logged and timeline times versus the video-coded times. |
| `video_events.py` | Shared helpers: video-time parsing, bag sampling, start pose, forward kinematics. |

End-effector distances use forward kinematics (Kinova Gen3 DH parameters plus a
12.4 cm tool offset). `/gen3_torque_control/ee_pose` is not used, because it is
frozen while torque mode is on; with torque off the FK matches it to within 0.3 cm.

Typical run after changing the video coding:

```
source /opt/ros/kilted/setup.bash
python3 add_video_events.py && python3 procedure_summary.py
```
