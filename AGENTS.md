# Agent rules for GIAVA

These rules apply to any coding agent (Codex, Claude Code, others) and to anyone scripting against the real robot from this repo. They come from incidents on this rig; follow them even when a task seems to call for an exception, and ask the operator instead.

## Real-robot safety

1. **Never start, restart, or stop the arm drivers while any arm is torqued on and not in its rest pose.** This covers `roslaunch av_aloha 3arms_teleop.launch`, `xs_sdk`, `robot_state_publisher`, and anything else that registers ROS nodes under the same names. A second launch shuts the running drivers down ("new node registered with same name") with the arms mid-pose. Check the arm poses first; if any arm is away from rest, stop and ask the operator.
2. **Ask before moving an arm.** Confirm the drivers are up, nothing else is commanding that arm (teleop, `data_collection.py`, rollout, another agent), and the workspace is clear. Run a dry run first when the tool has one.
3. **Plan motion from the servos' commanded joint targets, not the measured joints.** Under gravity the measured joints sit below the commanded ones; a move planned from measured joints first commands the arm down by that sag, and each emergency hold at the measured position (`estop.py`) sinks it further. A fresh Interbotix process starts `joint_commands` at the measured position, so the first move of a new process needs care.
4. **Recover from table contact with a straight Cartesian lift**, slowly, with the first command already above the sag (about 25 mm). Do not use a joint-space move near the table: it can sweep the fingertip down before it rises.
5. **Keep the table gate on and treat a halt as information.** When a measured-position guard stops the arm, stop issuing commands and tell the operator what happened before trying to recover. `calibration/workspace_limits.json` is still unmeasured, so nothing checks the frame bars.
6. **Cameras:** `calibration/reset_cameras.py` resets every RealSense device at once. Only run it when no other process is using any camera.

## Working on shared code

- Some files here are untracked by git (for example `interbotix_ws/src/av_aloha/reconstruction/cube_track_6dof.py`). Back up an untracked file before editing it, and never redirect command output onto a source file.
- Do not commit on someone's behalf unless asked.
