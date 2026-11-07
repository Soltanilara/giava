# sim/ — GIAVA tabletop in MuJoCo, built for sim-to-real

Started 2026-10-15. The goal: a sim of the real rig that is close enough to train in and
transfer from. That means the same geometry, the same cameras and lens, the same actuator
behaviour and the same data format as the real robot. It should also stay useful to whoever
in the lab uses the arms next.

Everything runs in `gym_av312`, headless on the GPU by default (`MUJOCO_GL=egl`).
For the interactive viewer, run `MUJOCO_GL=glfw python sim/sim_env.py --view`.

## What is here

| file | what it does |
|---|---|
| `build_scene.py` | builds the scene from `giava.urdf`: table, black frame, three arms at their measured bases, cameras, actuators, lights, backdrop |
| `sim_env.py` | `GiavaSim`: the real robot's interface. Takes a 7-d absolute joint goal + gripper motor angle at 50 Hz; returns quantised state, velocity and current in mA, the camera images, and privileged ground truth |
| `actuator.py` | Dynamixel model: latency → velocity-capped profile → P-only loop on 4096-count encoders → PWM into a motor with back-EMF. Also the gripper |
| `cameras.py` | real intrinsics and lens distortion per camera; poses from calibration, `params/cameras.json`, or estimates |
| `compare_real.py` | renders the sim next to a real frame from the same joint state, as an overlay. **Use this to check anything visual** |
| `fit_camera.py` | fits a camera pose from clicks on recorded frames, using fingertip FK as the 3D points |
| `textures_from_real.py` | cuts the table wood and the shelving backdrop out of real frames |
| `domain_rand.py` | randomises around the measured rig: `none` / `light` / `full` |
| `tasks/peg_insertion.py` | the task: a square peg and a block with a hole, poses randomised, clearance as a parameter |
| `tasks/expert.py` | scripted expert with recovery: re-grasp after a miss or drop, lift-and-retry after hitting the hole edge; `takeover()` from any state |
| `tasks/perturb.py` | DART perturbations (pushes, gripper slips); the label stays what the expert wanted |
| `tasks/play.py` | scripted play: random primitives (reach, hover, pick, place, insert, extract) with instructions |
| `tasks/supervisor.py` | when an oracle "operator" takes over from a policy (dropped / misaligned / stuck / stalled / fallen) |
| `tasks/labels.py` | dense per-frame labels from ground truth (phase, relations in operator words, contacts, error, hint) |
| `tasks/export_stl.py` | STLs of the peg and block from the same numbers the sim uses |
| `generate.py` | simulates a **pool** of episodes (physics + dense labels, no images): sources expert / perturbed / play / policy |
| `render_dataset.py` | renders pools into a LeRobot dataset with **the real recorder's schema** + `meta.json`, outcomes, labels; verified |
| `eval_policy.py` | a checkpoint on held-out val/test scenes, matched to its training sim automatically; stage funnel; paired `--compare` |
| `annotate_gt.py` | ground truth into lerobot's language columns (plan / subtask), on a copy |
| `trajectory.py`, `procs.py` | pool format + seed splits + code fingerprint; worker-process waiting |
| `collect_sim.py` | one-shot generate + render, for small runs |
| `study/scaling_study.sh` | the 10/100/1k/10k + corrections study, step by step (prints unless `GO=1`) |
| `sysid/` | system identification: `read_registers.py`, `excite_real.py`, `fit_actuator.py`, `programs.py`, `trials.py` |
| `selftest.py` | hardware-free checks (lens projection, fit recovery, profile, droop, replay render, determinism, takeover, schema) |
| `params/` | `scene.json`, `cameras.json`, `actuators.json` (fitted), `motor_registers.json` (written tomorrow) |

## Quick start

```bash
python sim/selftest.py                                  # 12 checks
python sim/sim_env.py                                   # renders every camera -> sim/generated/preview/
python sim/compare_real.py --dataset <run_dir> --index 300
python sim/domain_rand.py --level light --n 8           # contact sheet
python sim/collect_sim.py --episodes 50 --name peg_insertion   # small runs; the study uses generate + render
python sim/tasks/export_stl.py                          # parts to print
```

## The data study (2026-11-02)

The pipeline for Ian's question ("10 / 100 / 1k / 10k demos, then correction and
intervention data") is written up step by step, with the reasons, in
**`docs/SIM_PEG_STUDY.md`**. In short: `generate.py` makes pools fast (physics only),
`render_dataset.py` turns them into datasets (nested by seed), `train_real.py --policy
flow` trains lerobot's flow-matching DiT (env `vla312`), and `eval_policy.py` scores
it on held-out scenes. The clean expert is 1000/1000 on DR light.

## Where every number comes from

| thing | source | how good |
|---|---|---|
| arm bases, links, fingers | `giava.urdf` (1040 mm spacing, touch-calibrated left base) | measured |
| gripper mass | URDF, **with a fix**: `*_gripper_plate` and `*_gripper_camera` each copy the full 0.42 kg gripper inertial, so the wrist would carry ~1.26 kg. The sim gives the plate ~0 and the camera 60 g. Worth fixing in the URDF itself | fixed in sim only |
| TCP | `calibration/tcp_offsets.json`, 127.5 mm | measured |
| table plane, top_scene height and tilt | the flat chessboard of 2026-10-11 (`origin.json`) | measured |
| top_scene x, y, yaw | 2D fit to the three arm bases read off `origin_top_scene.png` (3/17/15 mm residual) | ~1 cm, ~1° |
| low_scene | top_scene composed with `stereo_20261011_162542.json` | as good as top_scene |
| right_wrist pose | nominal mount from `camera_mount.py` (never hand-eye calibrated) | unknown |
| OAK pose, OAK intrinsics | nominal | **unmeasured** |
| intrinsics + distortion (D405s) | factory, via `reconstruction/` | good; `selftest` matches to <1 px |
| frame bars, table extent | rays through the measured table plane | ~1–2 cm; near outer bar not seen |
| table texture | median over 37 real frames, then rebuilt from real wood samples | real |
| backdrop | real shelving from low_scene + top_scene; procedural where nobody saw it | real where seen |
| actuator | `params/actuators.json`: **preliminary fit on teleop data** (below) | see below |
| gripper force | datasheet + current limit 100 (269 mA) | **unmeasured** |
| peg contact (friction 0.8, solref) | defaults | **unmeasured** |

## Results so far

**Cameras.** The `compare_real.py` overlays on the 2026-10-11 frames line up to about 10–20 px
in top_scene; most of that error is the eyeballed base pixels. low_scene lines up closely,
real shelving included. The rectified table texture came out square and straight, which is an
independent check on the pose.

**Actuator, preliminary** (`outputs/sysid/20261016_001402_teleop_prelim/`).
Fit on 4 teleop episodes of `transfer_flower/20260903_214256`; scored on 4 other episodes.

| held-out | waist | shoulder | elbow | forearm roll | wrist angle | wrist rotate | current (sh/el) |
|---|---|---|---|---|---|---|---|
| datasheet model | 16.6 | 35.1 | 25.6 | 20.5 | 18.3 | 27.5 mrad | ~600 mA |
| fitted | 10.7 | **5.2** | **4.0** | 12.0 | 10.1 | 16.0 mrad | ~90 mA |

Latency fits to 28 ms; the independent xcorr measurement in August gave ~24 ms. Three things
this fit **cannot** settle, and tomorrow's sessions are designed for each:

1. **torque_scale came out 1.2–3.0**: the sim needed about 2× the datasheet torque per unit
   duty to match both droop and current. Statically that is indistinguishable from the URDF
   link masses being about 2× too heavy, because both halve droop AND current. The
   **payload test** separates them.
2. **armature and damping** hit their bounds on several joints. Smooth teleop motion does not
   excite inertia; the chirps will.
3. **The fast opening move** of an episode still lags the sim slightly. The step responses
   will show whether that is the profile, the motor's speed limit or latency.

## Lab day: system ID and calibration, in order

Total ≈ 4–5 h, plus print time. Start the print first.

**0. Print the parts** (start immediately). Run `python sim/tasks/export_stl.py`, then
print `peg_20mm.stl` and `block_2.0mm_clearance.stl`. When done, **measure the peg and hole
with calipers** and put the measured clearance into `PegInsertion(clearance=...)`.

**1. Read the servos, cold** (2 min, before anything moves):
```bash
python sim/sysid/read_registers.py --arm right
```
Check the model numbers (7× XM540-W270 + 2× XM430-W350 expected), P/I/D gains, PV/PA,
voltage and temperature. The file it writes overrides the defaults automatically. Also note
one Present_Current reading next to `joint_states.effort` for the same joint at the same
moment, to confirm effort really is mA.

**2. Tape measurements** (15 min) → `params/scene.json`, then set `measured: true`:
table x/y edges and height; every frame bar's centre line (outer far, outer left/right,
outer **near**, inner left/right, crossbar); bar width and height; and roughly how far the
shelving is behind the table (`room.far_wall_y`).

**3. Camera poses** (30–45 min). Do both of these and compare:
- the proper anchor: `calibration/scene_extrinsics.py anchor` with `world_view.py`'s Measure
  tab (existing procedure), then `write`
- `fit_camera.py` from clicks: record a short teleop session that sweeps the fingertip
  over the table at several heights, then
  `python sim/fit_camera.py --dataset <run> --camera top_scene --click` (about 15 clicks)
  and the same for `low_scene`. Also try `oak_left`; it fits the OAK mount as a fixed
  transform on the middle arm.

If the two disagree by more than ~1 cm, find out why before trusting either. Then
`compare_real.py` on fresh frames. With the table cleared, also run
`python sim/textures_from_real.py --dataset <that run>` for fresh textures.

**4. Excitation sessions** (each prints its plan and simulates it first; `--go` moves the robot):
```bash
python sim/sysid/excite_real.py --program hold steps --joints 0 --scale 0.5 --go   # first: watch it
python sim/sysid/excite_real.py --program standard --go --note "cold"             # ~7 min
python sim/sysid/excite_real.py --program hold poses --payload-kg 0.30 --go       # PAYLOAD TEST
python sim/sysid/excite_real.py --program standard --go --note "warm, +30 min"
python sim/sysid/excite_real.py --replay-dataset <teleop run> --episode 5 --go    # validation
```
- **Payload test:** grip or tape a weighed mass (200–500 g; weigh it) at the fingertips.
  This is the single most informative run of the day: it pins torque per amp independently
  of the link masses.
- **Gripper:** close on nothing (that's the `gripper` segment), then close on the printed
  peg. Then measure grip force by squeezing a kitchen or luggage scale between the fingers
  at full close. That sets `gripper.current_limit_ma` → force.
- Keep the other two arms parked. Ctrl-C halts in place with torque on.

**5. Fit and judge** (20–40 min of compute):
```bash
python sim/sysid/fit_actuator.py sim/sysid/logs/<cold> sim/sysid/logs/<payload> --fit-mass \
    --validate-dataset <teleop run> --val-episodes 3 17 41 70
```
Judge it on the **VALIDATION** table only (multisine plus teleop episodes it never saw).
Reasonable targets: under 5 mrad per joint, under 100 mA, residual lag under 10 ms. Then
score the warm session with `--score-only`; the difference between cold and warm shows how
much `torque_scale` should be randomised.

**6. Sim-to-real check:** collect a few sim episodes with `--dr none`, replay their
`action` streams on the real arm with `excite_real.py --replay-dataset`, and compare joint
traces. Also compare camera frames with `compare_real.py`. This is the end-to-end test.

## Known gaps (honest list)

- Camera poses are estimates (~1 cm) until step 3. The wrist and OAK mounts are nominal.
- The actuator fit is preliminary; see the three points under Results.
- Gripper force and peg friction are unmeasured.
- The expert: 1000/1000 clean at 2 mm clearance (2026-11-02, after the yaw choice was
  fixed to score options along the arm's actual path). A peg knocked onto its side is
  unrecoverable by anything scripted.
- Rendering is ~15 s per episode per worker (three cameras, 240×320) and the video is
  what fills disks: plan ~20 KB per frame. See `docs/SIM_PEG_STUDY.md`.
- The flow policy needs `transformers` (env `vla312`). lerobot's language columns need
  HF `datasets` >= 4, which no env on lara98 has.
- `transfer_flower/20260903_214256` stored `observation.timestamps.*` as float32, constant
  within an episode. The recorder has used float64 since; older runs can only use the
  nominal 50 Hz clock.
- In `gym_av312`, `import numpy` then `import lerobot.policies.factory` segfaults. Every tool
  here imports torch first.

## How this connects to the research

- **Dense labels:** every sim frame has exact labels (`meta/sim_labels.jsonl`). They are
  ground truth to score and fine-tune a VLM labeller before trusting it on real episodes.
- **Recovery data:** the expert's retries and re-grasps are labelled corrections from the
  policy-like states they recover from.
- **Kai's A/B/C study and Ian's 10/100/1k/10k sweep:** both are loops over `collect_sim.py`
  and a trainer.
- **RL later:** the actuator model is plain numpy over a MuJoCo model, so it can move to
  MJX/JAX for batched RL. Success-guided sampling (SGS) needs exactly what `PegInsertion`
  already exposes: a success signal and randomisable initial poses.
