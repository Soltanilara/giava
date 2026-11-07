# Readability pass — the arm-running code

Line-by-line read of everything that moves the arms, asking of each comment and
each file: is this still true, and is it needed?  Reading order is bottom-up:
the leaves make the big loop files comprehensible.

Status: `[ ]` not started · `[~]` in progress · `[x]` done · `[?]` open question

Import closure check (2026-10-08): 41 of 42 modules in `data_collection/` are
reachable from an arm entry point.  The one orphan is `oak_stereo_calibrate.py`.

---

## Tier 0 — config and geometry (read first, they define the vocabulary)

- [x] `arm_config.py` (80) — done; trimmed from ~160
- [ ] `paths.py` (92)
- [ ] `transform_utils.py` (351)
- [ ] `jax_platform.py` (110) — trimmed 137→110 on 2026-09-21
- [ ] `data_col_config.py` (779) — the knob store; expect the most stale comments

## Tier 1 — the driver seam and the solver

- [ ] `robot_kinematics.py` (54) — new 2026-09-21, pure FK, no hardware
- [ ] `robot_control.py` (990) — `create_robot`, `apply_profile_limits`, `sync_robot_state`, `move_arms_together`
- [ ] `study_ik.py` (519) — the coupled 3-arm solve + driver↔URDF waist frame
- [ ] `gripper.py` (183) — `current_based_position`

## Tier 2 — safety layers (the three different time horizons)

- [ ] `capsule_gate.py` (1101) — biggest safety file
- [ ] `gjk.py` (406) — exact convex distance, only used by `capsule_gate`
- [ ] `multi_capsule.py` (260) — fitted decomposition, only used by `capsule_gate`
- [ ] `table_gate.py` (345) — the gate that actually fires
- [ ] `servo_health.py` (1085) — stall gate, overload, `FaultRecorder`
- [ ] `waist_travel.py` (199) — driver-space travel limit; live in the loop
- [ ] `tube_mpc_hook.py` (288) — adapter to `tube_mpc/`

## Tier 3 — the loops

- [~] `data_collection.py` (3230) — in progress as of 2026-10-04
- [ ] `teleop.py` (1372)
- [ ] `replay_episode.py` (869)
- [ ] `rollout_policy.py` (2621)
- [ ] `policy_driver.py` (297) — DAgger takeover
- [ ] `move_arms.py` (148) — standalone, used constantly

## Tier 4 — sensing and recording (needed to run, not the arms themselves)

- [ ] `camera_manager.py` (1065)
- [ ] `dataset.py` (1227)
- [ ] `log.py` (495) — `robustness.jsonl`
- [ ] `headset_link.py` (60)
- [ ] `gvlink_headset.py` (838)
- [ ] `headset_utils.py` (165)

## Tier 5 — task-specific / feature extractors

- [ ] `scene_features.py` (236)
- [ ] `wrist_features.py` (214)
- [ ] `eedist_features.py` (95)
- [ ] `object_mask.py` (46)
- [ ] `scene_snapshots.py` (101)
- [ ] `place_grid.py` (231)
- [ ] `shape_sorter.py` (270)
- [ ] `canonicalize_waist.py` (195)
- [ ] `auto_reset.py` (352)

## In-tree docs to re-check against the code

- [ ] `FRAMES.md` (74)
- [ ] `TELEOP_MATH.md` (133)
- [ ] `HEADSET.md` (161)
- [ ] `SHAPE_SORTER.md` (130)

---

## Open questions — files I would ask about before reading them

- [?] **`oak_stereo_calibrate.py` (596)** — imported by nothing. A standalone
  calibration tool sitting in the runtime directory. By the reorg's own rule it
  belongs in `calibration/`. Move?
- [?] **`webrtc_headset.py` (446)** — the pre-Unity transport, reachable only
  via `GIAVA_HEADSET_TRANSPORT=webrtc`. `headset_link.py` says both are kept
  "because they pair with different builds of the app". Do you still have a
  build that needs it? If not: 446 lines plus the branch in `headset_link.py`
  plus a kwargs-stripping list.
- [x] **`oak_preview.py`** — read 2026-10-08, cut 650 → 258. Kept the subprocess,
  shared block, seqlock, orphan check and REC badge; dropped everything else.
- [?] **`stereo_calib_live.py` (312)** — live stereo calibration imported by
  `teleop.py`. Calibration inside the teleop loop is a surprising place for it.
- [?] **`canonicalize_waist.py` (195)** — split personality: the `--src/--dst`
  dataset rewriter is offline tooling, but `canonical_branch()` is live in
  `rollout_policy.py` at 5 sites. Same shape as the `build_mask_dataset` /
  `object_mask` split. Move the CLI to `dataset_builders/`, keep the function?
- [?] **`shape_sorter.py` (270) + `place_grid.py` (231) + `SHAPE_SORTER.md`** —
  task-specific. Still an active task, or flower-only now?
- [?] **`auto_reset.py` (352)** — written, wired to `--auto-reset`, never
  hardware-tested. Keep as-is until tested, or read it now?
- [?] **`eedist_features.py` + `object_mask.py`** — ablation leftovers from the
  flower variants. Still feeding anything you plan to run?

---

## 2026-10-08 — mechanical audit of the whole directory

Tools: pyflakes, plus an AST scan for top-level names referenced nowhere else in
the repo (searched all of `giava/`, not just this package).  Applied the same
day, uncommitted:

- **Deleted, verified unreferenced anywhere:** `transform_utils` `exp2mat`,
  `limit_pose`, `adjoint`, `exp2rot`, `skew_sym`, `quat2axisangle`,
  `matrix_to_pose7` (that last one used an `R` that was never imported, so it
  would have crashed on first call); `gjk.gjk_distance_hulls`;
  `multi_capsule.pair_distance`; `servo_health.read_profile_mode`;
  `study_ik.build_study_ik` (its "always all three arms" rationale moved onto
  the `CoupledStudyIK` docstring); `robot_control` `safe_move_arm_joints`,
  `set_gripper`, `REPLAY_MAX_JOINT_STEP_*`; `data_col_config` `_STUDY_IK_CACHE`,
  `_STUDY_IK_NOTICE`, and its byte-identical copy of `quat_xyzw_to_wxyz` (now
  imported from `transform_utils`).
- **Unused imports removed** in 13 files; `replay_episode.py` lost a dead
  module-level `waist_turn_shift`.
- **Left alone on purpose:** `act_objhead` / `act_sorterhead` imports (they
  register checkpoint classes), `robot_control.build_robot_model` (re-export
  used by three loops).

Still open from the audit:

- [ ] `data_collection.py`: unused imports `move_to_named_pose`,
  `move_to_named_poses`, `update_gripper`, `session_yaw_remap`; dead locals
  `stats = SessionStats()` and `full_joint_velocity_limits`; unreferenced
  `mark_episode_discarded`.  (Not touched — the file was open.)
- [?] **Operator tools nothing calls:** `gripper.reboot_gripper`,
  `test_gripper`, `print_gripper_registers`; `robot_control.torque_off`
  (`torque_on` is used by two debug scripts).  Keep if you call them from a
  REPL; otherwise they are 60 lines.
- [?] **`transform_utils.py` is now half debug-only:** of 13 functions the
  runtime uses 6 (`quat2mat`, `pose2mat`, `mat2pose`, `mat2quat`,
  `session_yaw_remap`, `quat_xyzw_to_wxyz`).  The other 7 are reached only
  from `debug/headset_control.py` and `debug/analyze_probe.py`.  And
  `headset_utils.py` defines its own `mat2pose` / `pose2mat` with a different
  convention (scipy, xyzw) from `transform_utils` (numba, wxyz) — same names,
  different answers.
- [?] **Near-duplicates:** `_blue_mask` in `scene_features.py` and
  `wrist_features.py` differ only in which threshold constants they read;
  `_is_finger` is byte-identical in `capsule_gate.py` and `table_gate.py`;
  `keyboard_listener`, `select_mode` and `now` are each defined in two or
  three of the loop files.
- [ ] **The three loop `main()`s:** `data_collection.py` ~2300 lines,
  `rollout_policy.py` 1385, `teleop.py` 931.  The map you already wrote for
  `data_collection.py` (flags / headset / cameras+robots / dataset / loop) is
  the natural function boundary.
- [ ] **Comment density, where "is this still true" pays most:**
  `data_collection.py` 792 comment lines (28 %), `capsule_gate.py` 361 (36 %),
  `data_col_config.py` 242 (31 %).
- [ ] **Housekeeping:** `teleop_timing.log` is a 0-byte file in the code dir;
  `training_runs_manifest.csv` and `signalingSettings.json` sit untracked and
  un-ignored next to the code; `reference_frames/` likewise;
  `docs/CHANGELOG_JULY_ONWARD.md` still names `collision_modes.py`.
