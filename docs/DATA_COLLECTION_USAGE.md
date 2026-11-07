# Data collection: how to run it and how to tune the feel

Written 2026-10-08, after the collision switches were removed. This is the
operator's page: what to type, what every flag and key does, and which knobs
change how the arms respond to your hands. For what the code is and why, see
[DATA_COLLECTION.md](DATA_COLLECTION.md) and [IK.md](IK.md).

Everything below runs from `interbotix_ws/src/av_aloha/data_collection/`
with the `gym_av312` env active and the Interbotix driver up.

---

## 1. Quick start

```bash
# default session: all three arms, task 7 (flower), no scene cameras
python data_collection.py

# right arm + camera arm, scene cameras on, OAK preview on the monitor
python data_collection.py --mode right_av --scene-cams top,low --preview

# shape sorter, 30 episodes per piece as the goal, resume yesterday's run
python data_collection.py --task shape_sorter --episodes 30 --resume latest

# teleop only, nothing recorded
python teleop.py --mode right_av
```

Then put the headset on, squeeze a grip button, and the arm follows your
hand from wherever it is parked. Press `r` on the keyboard to start an
episode, `ss` or `sf` to save it, `q` to quit.

`python data_collection.py --help` prints every flag. An unknown flag is
rejected in the shell before any hardware is touched.

---

## 2. Flags

| flag | default | what it does |
|---|---|---|
| `episode_index` (positional) | 0 | starting hint only; the dataset assigns the real index on `r` |
| `--mode` | `all` | which arms are live: `all`, `bimanual`, `left`, `right`, `middle`, `left_av`, `right_av` |
| `--task NAME` | flower task | task string stamped on every frame |
| `--target PIECE` | none | shape sorter: which piece to start on |
| `--episodes N` | none | soft per-target goal; the save line counts toward it |
| `--resume TIMESTAMP\|latest` | new run | append episodes to an existing run |
| `--no-cycle` | off | keep `--target` fixed instead of stepping the round-robin |
| `--start-pose NAME` | `forward` | where the arms park at start and on `i` |
| `--quit-pose NAME` | `rest` | where the arms park on `q` |
| `--inactive-pose NAME` | `rest` | where the arms this mode does NOT drive are assumed to be |
| `--scene-cams` | `none` | `top`, `low`, or `top,low`: record the fixed scene cameras |
| `--preview [left\|right\|both]` | off | OAK stereo on the monitor; bare `--preview` means left |
| `--fovea on\|off` | on | foveated headset stream |
| `--coarse-scale F` | 0.35 | fovea atlas: size of the blurred periphery (lower = blurrier) |
| `--fovea-scale F` | 0.5 | fovea atlas: size of the sharp patch (lower = smaller) |
| `--policy CKPT` | none | human-gated DAgger: the policy drives arms you are not gripping |
| `--policy-n-action-steps N` | checkpoint's | override the policy's action horizon |
| `--replicate SNAPDIR` | none | ghost a rollout's scene snapshots over the live cameras before each episode |
| `--replicate-episodes 0,2,7` | all | which snapshots to replicate |
| `--place-grid` | off | overlay the placement lattice on top_scene between episodes |

Put the episode index before `--preview`, or write `--preview=left`,
otherwise the bare flag swallows the number.

---

## 3. Keys and buttons

### Headset

| control | does |
|---|---|
| X (left controller, button one) | left arm follows the left hand while held |
| A (right controller, button one) | right arm follows the right hand while held |
| Y (left controller, button two) | camera arm follows the head while held |
| either grip | camera arm also follows the head whenever a gripper arm is driven |
| triggers | grippers |
| B (right two) | touch-record sample, only with `GIAVA_TOUCH_RECORD=1` |

Releasing a button holds that arm where it is. Pressing again re-anchors:
the arm follows your hand from where the arm is, not from where it was.

### Keyboard, recording

| key | does |
|---|---|
| `r` | start recording an episode (frames begin on the first grip, see record gate below) |
| `ss` | save the episode as a SUCCESS |
| `sf` | save the episode as a FAILURE (kept, labelled) |
| `ss triangle` / `ss t` | save, relabelling the target |
| `d` | discard the episode; the index is reused |
| `target PIECE` | set the shape-sorter target for the next episode |
| `cr` / `tr` / `fr` | shape sorter: set cube / triangle / flower as target AND start recording |
| `next` | advance the piece round-robin |
| `p` | DAgger: play / pause the policy |
| `rep N`, `rep next`, `rep list` | move the `--replicate` cursor |

### Keyboard, arms and session

| key | does |
|---|---|
| `i` | re-park every active arm at `--start-pose` |
| `iforward`, `irest`, `ihigh`, `ilow`, `imed` | re-park at that pose |
| `sync` | adopt the encoders as truth (after moving an arm by hand or by script) |
| `clear` | release a servo watchdog hold |
| `e` | servo health report |
| `reboot` | clear a latched servo fault |
| `profile` / `shadow` | motion-profile check / master-shadow check |
| `?` / `status` | session status |
| `,` `.` `-` `=` | headset eye convergence and zoom (view only, not recorded) |
| `q` | quit: park at `--quit-pose`, finalize the dataset |
| `qh` | quit but hold position with torque on |

---

## 4. Tuning the feel

### The chain, so the knobs make sense

Every tick, per gripper arm:

1. hand displacement since the grip was pressed, in headset frame
2. remapped into the robot frame
3. multiplied by **position scale** (rotation by **rotation scale**)
4. low-pass filtered (fixed alpha 0.3)
5. clamped to at most **2 cm** of travel from where the arm is now
6. coupled IK for all three arms, with smoothing, centering, collision and table costs
7. per-joint step clamp against the driver's limits
8. capsule gate and table gate on the final command
9. sent to the servos

The knobs below act on steps 3, 5, 6, and the loop rate. Everything is an
environment variable, so you set it on the command line in front of the
script and nothing is edited:

```bash
GIAVA_POS_SCALE=1.0 GIAVA_ROT_SCALE=0.7 python data_collection.py --mode right_av
```

Every value you set is recorded in the run's `teleop_config.json`.

### The knobs

| variable | default | effect | raise it | lower it |
|---|---|---|---|---|
| `GIAVA_POS_SCALE` | 1.35 | metres of arm per metre of hand | bigger reach, less precision | finer control, more arm travel per task |
| `GIAVA_ROT_SCALE` | 1.0 | gripper rotation per wrist rotation | twitchier wrist | calmer wrist, more wrist travel per task |
| `GIAVA_CONTROL_HZ` | 50 | loop rate and dataset fps | smoother, more IK overruns | fewer overruns, coarser data |
| `GIAVA_IK_SMOOTHING_W` | 0.05 | IK penalty on joint motion per tick | smoother, laggier | more responsive, jerkier |
| `GIAVA_IK_ORI_W` | 10 | how hard IK holds commanded orientation | stiffer wrist, more shoulder swing | position-led, wrist drifts |
| `GIAVA_IK_POS_W` | 50 | how hard IK holds commanded position | tighter tracking | softer tracking |
| `GIAVA_MAX_EE_ANG_STEP` | 0 (off) | per-tick cap on gripper rotation, rad | n/a | 0.05 tames wrist flicks |
| `GIAVA_CAM_POS_SCALE` | 0.6 | camera arm metres per metre of head | camera chases head more | calmer camera |
| `GIAVA_CAM_DEADBAND_M` | 0.015 | head motion ignored below this, m | steadier camera, less responsive | camera follows breathing |
| `GIAVA_IK_POS_W_MIDDLE` / `GIAVA_IK_ORI_W_MIDDLE` | 10 / 25 | camera arm: position vs gaze direction | | |
| `GIAVA_MAX_ENGAGE_S` | 0 (off) | dead-man timer: seconds one grip may drive | | |
| `GIAVA_GRIPPER_MODE` | `binary` | `analog` maps trigger travel to aperture | | |
| `GIAVA_MOVE_SPEED_FRAC` | 0.8 | park and re-park speed, fraction of servo cap | faster parking | gentler parking |

Two values are hard-coded on purpose and need a code edit in
`data_col_config.py` if you ever want them: the low-pass alpha (0.3) and the
2 cm per-tick Cartesian clamp (`max_ee_step`). Both shape every recorded
dataset so far.

### Copy-paste presets

The current defaults are the ones Devi collects with. These are starting
points for other operators; try one, then move one knob at a time.

```bash
# DEFAULT (what the existing datasets were recorded with)
python data_collection.py

# GENTLE: for a first-time operator. Smaller reach, calmer wrist, smoother.
GIAVA_POS_SCALE=1.0 GIAVA_ROT_SCALE=0.7 GIAVA_IK_SMOOTHING_W=0.15 \
GIAVA_MAX_EE_ANG_STEP=0.05 python data_collection.py

# PRECISE: fine placement, small objects. Big hand motions for small arm motions.
GIAVA_POS_SCALE=0.7 GIAVA_ROT_SCALE=0.6 python data_collection.py

# REACHY: cover the whole table without walking.
GIAVA_POS_SCALE=1.8 python data_collection.py

# CALM CAMERA: the camera arm stops chasing your breathing.
GIAVA_CAM_POS_SCALE=0.4 GIAVA_CAM_DEADBAND_M=0.025 python data_collection.py

# RESPONSIVE: for an experienced operator who finds the default laggy.
GIAVA_IK_SMOOTHING_W=0.02 python data_collection.py

# LOW RATE: a laptop, or ik_overruns is high in the episode line.
GIAVA_CONTROL_HZ=25 python data_collection.py

# SAFETY NET for a new operator: arms disengage after 60 s of continuous grip.
GIAVA_MAX_ENGAGE_S=60 python data_collection.py
```

### The warning that goes with all of this

Scale, rate, and smoothing change the data, not just the feel. A dataset
mixing `GIAVA_POS_SCALE=1.35` and `0.7` episodes contains two different
hand-to-arm mappings, and a policy trained on it sees two different motion
statistics for the same task. Pick settings per dataset, write them in the
run notes, and do not change them between `--resume` sessions of the same
run. `GIAVA_CONTROL_HZ` is the strictest: it is the dataset's fps.

---

## 5. Other switches

Recording and session:

| variable | default | does |
|---|---|---|
| `GIAVA_RECORD_GATE` | `teleop` | frames start on the first grip after `r`; `all` records from `r` |
| `GIAVA_MIDDLE_BUTTON` | `either` | `y` makes Y the only thing that drives the camera arm |
| `GIAVA_SCENE_CAMS` | `none` | same as `--scene-cams` |
| `GIAVA_OAK_PREVIEW` | `off` | same as `--preview` |
| `GIAVA_SYNC_FRAMES` | 1 | pick per-camera frames nearest a shared instant; 0 = newest frame |
| `GIAVA_TUBE_MPC` | 0 | tube-MPC reference filter on the IK target; `GIAVA_TUBE_ARMS` picks arms |
| `GIAVA_TOUCH_RECORD` | 0 | B button appends a touch-calibration sample |
| `GIAVA_JAX_PLATFORM` | `gpu` | `cpu` forces the solver onto the CPU; `cuda` fails loudly without a GPU |
| `GIAVA_PROFILE_MODE` | `velocity` | servo profile mode. Leave it; the legacy mode froze arms |

Safety margins, all always on:

| variable | default | does |
|---|---|---|
| `GIAVA_CAPSULE_GATE_MARGIN` | 0.025 m | inter-arm structural standoff |
| `GIAVA_CAPSULE_GATE_MARGIN_FINGER` | 0.008 m | fingertip-to-fingertip standoff |
| `GIAVA_CAPSULE_GATE_MARGIN_CAMERA` | 0.032 m | anything near the camera housing |
| `GIAVA_CAPSULE_GATE_MARGIN_GRIPPER_PAIR` | 0.010 m | gripper body to gripper body |
| `GIAVA_TABLE_GATE_MARGIN` | 0.020 m | structural links above the table |
| `GIAVA_TABLE_GATE_MARGIN_FINGER` | 0.008 m | fingers above the table |
| `GIAVA_IK_COLLISION_MARGIN` / `_W` | 0.020 m / 100 | solver's soft inter-arm cost |
| `GIAVA_IK_TABLE_MARGIN` / `_W` | 0.020 m / 100 | solver's soft table cost |
| `GIAVA_CTRL_JUMP_GATE` | 1 | hold an arm when the controller pose jumps faster than a hand can move |

Diagnostics:

| variable | does |
|---|---|
| `GIAVA_LOG_CLEARANCE=1` | print the solver's minimum sphere clearance near the margin |
| `GIAVA_TRACK_LOG=1` | per-tick commanded vs measured end-effector pose, per arm |
| `GIAVA_DEBUG_HEAD=1` / `GIAVA_DEBUG_HANDS=1` | raw headset deltas |
| `GIAVA_QUIET_LIBAV=0` / `GIAVA_QUIET_SOLVER=0` | bring back the encoder and solver console chatter |

Headset stream (`GIAVA_X264_PRESET`, `GIAVA_X264_THREADS`, `GIAVA_X264_VBV_MS`,
`GIAVA_HEADSET_FPS`, `GIAVA_HEADSET_BITRATE_KBPS`, `GIAVA_RATE_DELAY_MS`) have
measured defaults set in `data_collection.py`. Do not lower
`GIAVA_RATE_DELAY_MS` below 150: that is the one that kept the stream from
collapsing to 800 kbps.

---

## 6. What a session leaves behind

| file | holds |
|---|---|
| `<run>/teleop_config.json` | every knob above as it was set, the start pose, the camera set |
| `<run>/meta/robustness.jsonl` | per-episode: IK solve times and overruns, gate blocks and scalings, tracking discontinuities, the start pose actually used |
| `<run>/episode_outcomes.jsonl` | the `ss` / `sf` verdict per episode |
| `<run>/snapshots/` | each episode's starting scene, for `--replicate` later |
| `<run>/camera_intrinsics.json` | written once at session start |

The episode line printed on save is the first place to look when motion felt
wrong: `ik_overruns=` counts solver ticks over the period, and
`capsule_gate_scaled=` / `table_gate_blocks=` say whether a gate was holding
you back.

---

## 7. What is always on and cannot be switched off

- the 180-sphere self-collision cost and the table cost inside the solver
- the inter-arm capsule gate with the exact GJK fine tier
- the table-floor gate
- the servo watchdog, stall gate and overload derate
- the controller jump gate (unless `GIAVA_CTRL_JUMP_GATE=0`)

Margins are tunable above. Presence is not.

---

## 8. Reproducible rollouts: comparing two policies fairly

The measured fact that drives this whole section: the SAME checkpoint,
rolled out on the SAME 17 scenes replicated to within a pixel, scored 8/17 one
day and 4/17 the next. Session-to-session drift (servo temperature, lighting,
how you score by eye) is larger than the effect a fine-tune produces. So a
comparison against yesterday's numbers measures the day, not the policy.

The rule: **two policies you want to compare must run on the same scene,
minutes apart, in the same session.** Everything below exists to make that
mechanical.

### What a rollout run writes

`python rollout_policy.py --checkpoint CKPT --engage ...` writes into
`rollouts/` (or `--out DIR`):

| artefact | what it is |
|---|---|
| `snapshots_<task>_<stamp>/epNN_<camera>.png` | each episode's STARTING scene, one PNG per scene camera |
| `snapshots_<task>_<stamp>/epNN_<camera>_end.png` | the scene when the episode ended |
| `rollout_<task>_<stamp>.jsonl` | one record per episode: checkpoint, cell, scene index, A/B arm, outcome fields, per-tick rows |
| `rollout_scores.jsonl` | your `--score` answers, appended across runs |
| `*.mp4` with `--video` | what the policy saw, tiled and annotated |

The start snapshots are the reference for every later comparison. Never run
with `--no-snapshots` on a run you might want to compare against.

### The scene-paired A/B, which is the one to use

```bash
python rollout_policy.py --engage --mode right_av \
    --checkpoint  runs/flower_act_base/checkpoints/last/pretrained_model \
    --checkpoint-b runs/flower_act_dagger/checkpoints/last/pretrained_model \
    --episodes 40 --cells A1,A2,A3,A4,B1,B2,B3,B4,C1,C2,C3,C4,D1,D2,D3,D4,R1,R2,R3,R4 \
    --place-grid --score --video --ab-seed 0
```

What happens:

1. 40 episodes means 20 scenes. Each scene is rolled out twice, once per
   checkpoint, back to back.
2. Which policy goes first is balanced: exactly half the scenes start with
   A, half with B, the assignment drawn from `--ab-seed`. (Independent coin
   flips were tried and came out 16 to 9, which is a real bias when "ran
   second" means warmer servos and an operator who has just watched the scene
   once.)
3. The driving checkpoint is printed. Blinding was removed on purpose: a
   single operator scoring by eye was found to guess, then score the guess.
   The pairing is what controls for scene setup, not the secrecy.
4. Each record carries `scene_index` and `ab_arm`, so the analysis pairs
   them without parsing anything.
5. Between the two rollouts of a scene, put the object back where it was.
   `--place-grid` names the nearest lattice cell on top_scene; the ghost
   window (below) is the precise tool.

Analyse with `../analysis/ab_report.py` (av_aloha/analysis), which runs an exact McNemar test on the
discordant scenes. Know the ceiling before you start: with 25 paired scenes
you need at least 6 one-sided discordant scenes for p < 0.05, so a 56% to 84%
swing lands near p = 0.065. Fewer than 5 of 20 scenes different is noise.

Constraints the script enforces: both checkpoints must take the same cameras
and the same state and action dimensions. They MAY differ on
`observation.environment_state`; that is exactly the object-centric ablation,
and each policy is fed only what its own config declares.

### Replicating a previous run's scenes

When the comparison has to span sessions anyway (a checkpoint that did not
exist yet, a different arm mode), replicate the scenes:

```bash
python rollout_policy.py --engage --mode right_av \
    --checkpoint runs/new_policy/checkpoints/last/pretrained_model \
    --replicate rollouts/snapshots_flower_20260909_143012 \
    --episodes 17 --score --video
```

Before each episode the live scene cameras are shown blended 50/50 with that
run's `epNN` snapshot. The object appears doubled until it is in the right
place and single when it is. Measured: a median 0.7 px from the reference
over 17 episodes, max 4 px, at roughly 2.5 mm per pixel on top_scene. The
window appears while the headset is off, because that is when you are at the
table.

This gives you matched scenes, but NOT a matched day. Treat the result as
weaker evidence than a same-session A/B, and say so in the writeup.

The same `--replicate DIR` works in `data_collection.py`, which is how a
targeted DAgger session records corrections at exactly the positions a policy
failed at: `--replicate-episodes 3,7,12` picks the failures by number.

### Hands-free resets

```bash
# dry run first: prints the plan, moves nothing
python auto_reset.py --cell B2
# then on hardware, standalone
python auto_reset.py --cell B2 --engage
# then inside a rollout
python rollout_policy.py --engage --auto-reset --cells A1,A2,B1,B2 --repeat 3 ...
```

Between rollouts the right arm picks the flower up and places it at the
episode's cell, using an affine fit from top_scene pixels to end-effector pose
(`giava/assets/flower_px2ee.json`, 11 mm median residual). Every waypoint is
IK-solved to convergence, FK-checked, and gate-checked before it moves.
Placement is verified by re-detection within `--reset-tol` pixels; after two
misses it asks you instead of looping. Flower only, single arm, needs
top_scene and `--gates on`. Refit the px-to-EE table with
`analysis/fit_px2ee.py` if the top camera, the table or the gripper moves.

### Things that silently break a comparison

- **Different start pose.** `--start-pose` defaults to what the training run
  recorded. If the two checkpoints trained on different start poses, pass one
  explicitly to both and note it. The middle arm's `forward` changed after the
  shape-sorter data was collected; use `middle=forward_demo` for those.
- **Different `--n-action-steps`.** It changes how closed-loop the rollout is
  and needs no retraining, so it is easy to set on one side and forget on the
  other. The A/B applies it to both.
- **Different control rate.** `--hz` defaults to the checkpoint's dataset fps.
  A 50 Hz policy run at 4 Hz is a different experiment; `--min-rate-frac`
  aborts an episode that falls below 70% of target for that reason.
- **Gates firing.** They fired zero times across the whole training set. A
  `capsule_gate_scaled` or `table_gate_blocks` count in the record means the
  policy left the demonstrated envelope; score it, but know that the gate
  shaped the outcome.
- **Scoring drift.** Score with `--score` immediately after each episode,
  against the same written rubric, and record the free-text note. The
  `score_grasp.py` metric on the recorded video is the operator-independent
  check when the by-eye numbers look surprising.
