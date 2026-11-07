# Peg insertion in sim: the data study setup

Set up 2026-11-02/03, from the conversation with Ian about one task done really well. Everything here lives in `interbotix_ws/src/av_aloha/sim/` (the MuJoCo GIAVA rig from October) plus a `flow` option in `policy_training/train_real.py`. **No experiment has been run.** Only the smoke tests listed at the end have run: tiny pools, a 300-step training run, and a few eval scenes, to prove each step works end to end.

The questions this is built to answer, in Ian's words:

1. Train on 10, 100, 1000, 10000 successful demos. Do you get to 100%? If not, **where is the gap** (which part of the task fails)?
2. Does adding **correction / intervention data** close that gap better than more demos?
3. Is there a **more scalable way to collect** useful data (interaction / play data, dense annotations) than the usual way?

The task is fixed: one red square peg, one blue block with a square hole, 2 mm clearance. Only the starting positions and yaws change, anywhere in the right arm's reach, and the region is the same for every data size.

```txt
generate.py  ──►  pool (physics + labels, no images)  ──►  render_dataset.py  ──►  LeRobot dataset
   ▲   sources: expert | perturbed | play | policy                                    │
   │                                                                                   ▼
   └──── generate.py --source policy  ◄──  checkpoint  ◄──  train_real.py --policy flow
                                              │
                                              ▼
                                       eval_policy.py  ──►  success, 95% CI, stage funnel
```

#### Running the study

<details>
<summary><b>Steps to run it (in order)</b></summary>

All of it is in one script that **prints** the commands and only runs them with `GO=1`. Do one step at a time and look at the output before the next.

```bash
cd ~/giava/interbotix_ws/src/av_aloha
conda activate vla312          # vla312 can do every step; gym_av312 cannot train/eval the flow policy

export SIM_ROOT=/path/to/a/big/disk/giava_sim     # required; see "Where the data goes"
bash sim/study/scaling_study.sh check             # prints the commands
GO=1 bash sim/study/scaling_study.sh check        # runs them
```

| step | what it does | rough cost |
| --- | --- | --- |
| `check` | `selftest.py`: 12 checks, including the pipeline ones | 3 min |
| `pools` | simulate 10k clean expert episodes, 2.5k perturbed (DART), 1k play | ~20 min on 16 CPU workers, ~4 GB |
| `render` | datasets `expert_10`, `_100`, `_1000`, `_10000` (nested) and two expert + DART mixes | hours; disk is the limit (see below) |
| `train` | one flow-matching policy per dataset, same recipe (`STEPS=60000`, batch 32) | the expensive part; see open decisions |
| `eval` | every checkpoint on 100 **val** scenes; pick one per run, then **test** | ~25 min per 100 episodes per worker |
| `dagger` | one intervention round on the 100-demo policy, retrain | |

Environment variables: `WORKERS` (default 16), `STEPS` (60000), `BATCH` (32).

</details>

<details>
<summary><b>Where the data goes, and how big it is</b></summary>

lara98's `/` has **under 10 GB free**, so `SIM_ROOT` has no default on purpose. Pick lara94 or another disk.

| thing | size (measured) |
| --- | --- |
| a pool episode (physics + labels) | ~280 KB → 10k episodes ≈ 3 GB |
| a rendered frame, 3 cameras at 240×320, lerobot default video settings | 16–22 KB → `expert_10000` ≈ 170–230 GB |
| same with `GIAVA_VIDEO_GOP=10` | ~4.8 KB → `expert_10000` ≈ 50 GB |

`render_dataset.py` renders one probe episode first, measures it, and refuses to start if the whole dataset will not fit.

**GOP is a real tradeoff.** lerobot's default puts a keyframe every 2 frames. That's large files, but cheap random access while training. GOP 10 is 3.4× smaller, but each training sample decodes up to 9 extra frames, and training was already data-loading bound in the smoke test (0.7 s data vs 0.3 s compute per step). Whatever you choose, **use it for every dataset in the sweep**. `meta.json` records it under `sim.encoder`.

</details>

#### Design choices, and why

<details>
<summary><b>1. One task, consistent demos first</b></summary>

- One peg, one hole, only positions and yaws randomised (Ian: "just randomizing initial positions, to keep it simple"). Peg insertion because the margin for error is small, so drift out of distribution shows up as misses.
- The spawn region is the whole reachable table for **every** data size. Ian: keep it the same size.
- The expert defaults to `--style clean`: the same speed, heights and timings every episode, so only the scene changes. Ian's point was that diverse data is imperfect data, so start consistent. `--style random` (speed, hover height, approach offset, grasp height) is there for the diversity experiments later.
- Domain randomisation defaults to `light` (real textures, small camera/light/actuator jitter). `full` (random textures, ±1.5 cm cameras, sensor noise) is for sim-to-real and makes the first question harder than it needs to be.

</details>

<details>
<summary><b>2. Physics first, pixels later</b></summary>

Simulating an episode takes ~1.4 s. Rendering three cameras for it and encoding video takes ~15 s, and the video is what fills the disk. So `generate.py` stores only physics: the full MuJoCo `qpos` every tick, plus everything a dataset row needs (state, velocity, effort, action, ee pose, env state, dense labels). `render_dataset.py` makes the images afterwards from `qpos`.

What that buys:

- a 10k-episode pool in minutes on CPUs
- the 10/100/1k/10k datasets are four renders of **one** pool, so the smaller sets are nested inside the bigger ones (fewer confounds across sizes)
- a different camera set, image size or DR choice later without re-simulating

The worry with this design is that rendered images might not match what a live rollout sees. Three things guard it. The renderer rebuilds the episode's scene with `reset(seed)`. It checks a fingerprint of every randomised model field against the one stored at generation time, and stops if they differ. And the selftest compares a re-render with the live render: they agree to within 1 gray level, which is how far two OpenGL contexts disagree on the same scene.

</details>

<details>
<summary><b>3. Seeds are scenes</b></summary>

- Episode `s` of any pool uses seed `s`, and the seed sets the peg/block poses and the DR draw. So `expert`, `perturbed` and `play` pools are **paired scene by scene**.
- "The first N episodes" means the first N seeds. That is what makes `expert_10 ⊂ expert_100 ⊂ …`.
- Training pools must use seeds below 10,000,000. `eval_policy.py` uses 10,000,000+ (`val`, for choosing checkpoints) and 20,000,000+ (`test`, the reported number). `generate.py` refuses seeds in the eval ranges, and `eval_policy.py` checks again against the dataset's own seed list.
- Every policy evaluated on a split sees the same scenes in the same order, so results are paired. `--compare` gives the McNemar test on the scenes where two policies disagree. This is the lesson from the real rollouts, where one checkpoint scored 8/17 vs 4/17 a day apart.

</details>

<details>
<summary><b>4. Nothing gets mixed up silently</b></summary>

- `pool.json` pins the settings that define an episode (source, task params, DR level, style, …) **and a fingerprint of the sim code**: the sim's Python, `params/*.json`, the real texture images, `giava.urdf` and `arm_config.py`. Extending a pool with different settings or code is refused, so use a new `--out`. This exists because on 2026-11-02 a pool was resumed across an expert fix and ended up holding two experts' episodes.
- Asking `render_dataset.py` for more episodes than a pool has is an error, never a smaller dataset.
- Every rendered dataset is verified: lerobot's metadata, frames and videos agree, and every episode length matches its trajectory, one for one.

</details>

<details>
<summary><b>5. Same format as the real robot</b></summary>

Datasets use `data_collection/dataset.py build_dataset_features("right", cameras)`, the real recorder's schema (the selftest checks it), plus `observation.environment_state` (11 numbers: peg and hole pose). They also get the files the real pipeline relies on: `meta.json` (what `train_real.py` checks) and `episode_outcomes.jsonl` in the dataset root (what `--successes-only` reads). Actions are absolute joint goals at 50 Hz through the Dynamixel model, as on the rig.

The old `collect_sim.py` wrote neither file in the right place, so `train_real.py` could not open a sim dataset at all. It also printed "dataset verified" whatever the verifier said. It is now a thin wrapper around generate + render.

</details>

<details>
<summary><b>6. Policy: flow matching, without writing a policy</b></summary>

lerobot 0.6 already has `multi_task_dit` (CLIP vision and text encoders, a diffusion transformer action head) with `objective="flow_matching"`. `train_real.py --policy flow` builds it with:

- horizon ≈ 1 s at the dataset's fps (50 ticks), half of it executed before re-planning, 2 observation frames
- 10 Euler steps at inference instead of the preset's 100 (flow matching paths are straight; 100 would make every chunk 10× slower in a 50 Hz loop)
- images squashed to a square and cropped to 224 (CLIP needs exactly 224×224; cropping a 4:3 image straight to 224 would cut off a quarter of top_scene, where the block can sit)

It needs `transformers`, so it runs in **`vla312`**. Never install transformers into `gym_av312`. Ian's view, that architecture matters less than data, is why this is the default rather than something custom.

</details>

<details>
<summary><b>7. Evaluation matches training automatically</b></summary>

`eval_policy.py --checkpoint X` reads the checkpoint's `train_config.json` → its dataset → `sim_config.json`, and rebuilds that exact sim: task params, clearance, DR level, cameras and image size. It refuses to run if the checkpoint and dataset disagree. The policy runs through `data_collection/policy_driver.PolicyDriver`, **the same code the real rollouts use**.

Per episode it records success (the peg held in the hole for 1 s) and the **stage funnel**: grasped → lifted → over_hole → entered → success, with the tick each was first reached. The funnel answers "where is the gap". The summary gives the success rate with a Wilson 95% interval (at 100 episodes that is about ±10 points, so do not read much into small differences).

</details>

<details>
<summary><b>8. Correction data without a policy: DART</b></summary>

`--source perturbed` runs the expert and, at random moments, pushes the arm off its path (1–3 cm, half a second to a second) or makes the gripper slip while carrying the peg. The frame records what the **expert wanted** from the disturbed state, not what was sent. This is DART (Laskey et al. 2017): the data shows the states that small errors lead to, each labelled with the correction. It needs no policy and no human. Recoveries (regrasp after a drop, retry after hitting the edge) happen naturally. About 3% of frames are inside a perturbation window, and those are flagged.

</details>

<details>
<summary><b>9. Intervention data: a policy drives, an oracle takes over</b></summary>

`--source policy --checkpoint X` lets a trained policy drive, and `tasks/supervisor.py` decides when a person would grab the controller:

| trigger | when |
| --- | --- |
| dropped | the peg was lifted and is now out of the fingers and not in the hole |
| misaligned | holding the peg within 12 mm above the hole, off-centre by more than half the clearance + 1.5 mm |
| stuck | pressing on the block top outside the hole for 0.5 s |
| stalled | no new stage for 8 s |
| fallen | peg on its side: nothing scripted can recover this, so the episode ends as a failure |

The expert then takes over from wherever the scene is (`PegExpert.takeover`). With `--handback recovered` it hands back once it has had the arm for at least 1 s, has the peg in hand and is carrying or inserting it, and nothing would trigger again. Those conditions exist because the first version ping-ponged control every tick.

When rendering, the policy's own frames are **dropped by default**. They carry the policy's own actions as labels, and training on them would teach the policy its mistakes. Each expert stretch becomes its own dataset episode (HG-DAgger). `--policy-frames keep` keeps whole episodes instead. This is the same machinery Kai's RaC study needs.

</details>

<details>
<summary><b>10. Play data and dense annotations</b></summary>

- `--source play`: the arm does 3–7 random primitives (reach, hover over the peg, hover over the hole, pick, place somewhere new, insert, pull out of the hole), each with an instruction like "put the peg down to the left of the blue block". Half the episodes end with pick → insert. This is the scripted version of "a robot doing random things, densely annotated": interaction data that costs nothing to collect.
- Every frame of every source has a dense label in `meta/sim_labels.jsonl.gz`: phase, where the peg is relative to the fingers and the hole (in operator directions, in cm), contacts, gripper aperture, insertion depth, tilt, yaw error, what is wrong, the correction in words, controller, perturbed, stage.
- `annotate_gt.py` writes the same ground truth into **lerobot's own language columns** (`plan` and `subtask` rows, the format of `lerobot-annotate`). That is the yardstick for a VLM labeller: run the VLM pipeline on a copy and compare against these before trusting it on real episodes.

</details>

#### Things that were broken and are now fixed

<details>
<summary><b>Found while checking the existing sim (with the evidence)</b></summary>

| problem | evidence | fix |
| --- | --- | --- |
| sim datasets unusable by `train_real.py` | no `meta.json`; outcomes under `meta/`; "verified" printed regardless | `collect_sim.py` → wrapper over generate + render |
| `full` DR rendered 19× slower than `none` | 50 ms vs 2.6 ms per tick (float64 noise on full-res images) | per-channel lookup table, noise at output size |
| observations one physics substep behind `qpos` | `mj_step` leaves positions from the start of its last substep | `mj_fwdPosition` after each control tick |
| grasp yaw put `wrist_rotate` at its 3.12 limit | 3/748, then 57/1000 failures; peg arrived 12–26° off | yaw options scored by IK along the actual path; **1000/1000** now |
| 4 of 16 workers died at start-up, parent hung for an hour | missing seeds were exactly 4 residues mod 16 | texture PNGs written atomically; parents notice dead workers (`procs.py`) |
| "in the hole" judged by depth alone | a peg on the table far away reads 40 mm "deep" | xy check added (play text, supervisor's `dropped`) |
| takeover/hand-back ping-pong | 4 hand-backs one tick after their takeovers | retry over the whole misaligned window; hand-back rules above |
| pool resumed across a code change | one pool held two experts' episodes | code fingerprint in `pool.json` |

</details>

#### Overview of the new and changed files

<details>
<summary><b>generate.py</b></summary>

Simulates episodes into a pool. Resumable: rerun the same command and finished seeds are skipped.

Usage

```txt
python sim/generate.py --source {expert,perturbed,play,policy} --n N --out POOL [options]
```

**Arguments**

- `--source`: `expert` (clean demos), `perturbed` (DART), `play`, `policy` (needs `--checkpoint`)
- `--n`, `--seed-start`: seeds `seed-start .. seed-start+n-1` (must stay below 10,000,000)
- `--dr {none,light,full}` (default `light`), `--style {clean,random}` (default `clean`), `--clearance` (default 0.002)
- `--workers` (default 16), `--gpus` (spread workers over GPUs; policy source only needs them)
- perturbed: `--p-push`, `--p-slip`, `--max-pushes`. play: `--p-finish-task`
- policy: `--checkpoint`, `--n-action-steps`, `--intervene {oracle,none}`, `--handback {none,recovered}`, `--stall-s`
- `--max-seconds`: episode cap (45 s, 90 s for play)

**Examples**

```txt
# the clean demo pool for the sweep
python sim/generate.py --source expert --n 10000 --out $SIM_ROOT/pools/expert

# a policy round with takeovers, on new scenes
python sim/generate.py --source policy --checkpoint <run>/checkpoints/last/pretrained_model \
    --n 200 --seed-start 100000 --handback recovered --out $SIM_ROOT/pools/dagger_r1 --workers 2 --gpus 0 1
```

</details>

<details>
<summary><b>render_dataset.py</b></summary>

Turns pools into one LeRobot dataset with the real recorder's schema.

Usage

```txt
python sim/render_dataset.py --take POOL[:N[:success|all|failure]] [--take ...] --out ROOT [options]
```

**Arguments**

- `--take`: the first N episodes of a pool, in seed order, that pass the filter (default `success` for expert/perturbed, `all` for play/policy). Repeat to mix pools; order is kept.
- `--cameras` (default `top_scene low_scene right_wrist`), `--size` (default `240x320`)
- `--action {label,executed}`: what the controller wanted (default) or what was sent
- `--task-text {task,instruction}`: the LeRobot task string; `instruction` uses each play segment's own instruction
- `--policy-frames {expert-segments,keep}`: for policy pools, see design choice 9
- `--workers`, `--gpus`, `--skip-disk-check`, `--keep-shards`

**Examples**

```txt
python sim/render_dataset.py --take $SIM_ROOT/pools/expert:1000 --out $SIM_ROOT/datasets/expert_1000
python sim/render_dataset.py --take $SIM_ROOT/pools/expert:1000 --take $SIM_ROOT/pools/perturbed:250 \
    --out $SIM_ROOT/datasets/expert_1000_dart_250
```

Output, besides the LeRobot files: `meta.json`, `episode_outcomes.jsonl`, `sim_config.json` (everything eval needs), `meta/sim_episodes.jsonl` (per episode: pool, seed, events, interventions, perturbations, play history), `meta/sim_labels.jsonl.gz` (one dense label per frame).

</details>

<details>
<summary><b>eval_policy.py</b></summary>

Usage

```txt
python sim/eval_policy.py --checkpoint CKPT/pretrained_model [--split val|test] [--episodes 100] [options]
python sim/eval_policy.py --compare EVAL_A EVAL_B
```

**Arguments**

- `--split` (default `val`), `--episodes` (default 100)
- `--n-action-steps`: override how much of each predicted chunk is executed
- `--videos K`: mp4s of the first K episodes (all cameras side by side)
- `--workers`, `--gpus`: each worker loads its own copy of the policy
- `--dataset`: only if the checkpoint's `train_config.json` does not point at it

Writes `results.jsonl` and `summary.json` next to the checkpoint (`sim_eval_<split>_<n>/`).

</details>

<details>
<summary><b>annotate_gt.py</b></summary>

```txt
python sim/annotate_gt.py ROOT --dry-run          # build and validate the rows, write nothing
python sim/annotate_gt.py ROOT --out COPY         # annotated copy
```

Always writes a **copy**. Reading lerobot's language columns needs HF `datasets` ≥ 4, and every env on lara98 has 3.3.2: a dataset with those columns cannot be opened there at all, even for training that ignores them. The script refuses to write unless the running env can read the result.

</details>

<details>
<summary><b>tasks/: perturb.py, play.py, supervisor.py, and changes to expert.py / peg_insertion.py</b></summary>

- `perturb.py`: the DART perturber (design choice 8)
- `play.py`: `PlayAgent`, a `PegExpert` that chains random primitives (design choice 10)
- `supervisor.py`: when the oracle intervenes (design choice 9); thresholds are dataclass fields, so "how early does the intervener step in" can be swept
- `expert.py`: `takeover()`; the measured hold height (TCP to peg bottom) used once the peg is grasped; `self.executed` vs the returned label; yaw options scored along the path; a `no_feasible_yaw` event if none is reachable
- `peg_insertion.py`: `peg_fallen`, and `StageTracker` / `STAGES` for the funnel

</details>

<details>
<summary><b>Smaller pieces: trajectory.py, procs.py, study/scaling_study.sh, selftest.py</b></summary>

- `trajectory.py`: the pool format (one `.npz` + `.labels.jsonl.gz` + `.json` per seed, written atomically, the `.json` last), the seed splits, and the code fingerprint
- `procs.py`: waiting on worker processes without hanging on a dead one
- `study/scaling_study.sh`: the steps above
- `selftest.py`: five new checks: replay render = live render, generation is deterministic, the expert recovers after a bad-policy takeover, sim schema = real schema, seed splits are disjoint

</details>

#### Measured so far

| what | number |
| --- | --- |
| clean expert, 1000 scenes, DR light | **1000/1000**, 18–26 s, peg yaw at insertion ≤ 0.36° |
| perturbed, 200 scenes | 196/200; 189 pushes, 55 slips fired; 108 regrasps, 14 retries |
| play, 200 episodes | reach 180/180, hover 179/179, pick 295/295, place 88/88, insert 156/169 |
| takeover after a 1.5 s bad-policy drift | 9/9 recoverable scenes; 3/12 left the peg on its side (unrecoverable) |
| generate | ~1.4 s per episode per CPU worker |
| render (3 cameras, 240×320) | ~15 s per episode per worker |
| flow policy | 214M params; batch 8 uses 10 GB; data-loading bound with 4 workers |
| eval | ~15 s of wall time per 20 s episode per worker |

#### Open decisions (yours)

- **Disk:** where `SIM_ROOT` lives, and lerobot's default GOP vs `GIAVA_VIDEO_GOP=10` (see above).
- **Training length:** the script uses the same 60k steps for every size, so 10 demos get seen far more often than 10k. The alternative is a fixed number of epochs. Either way, choose checkpoints on `val` only.
- **DART mix ratio:** the script uses 4:1 expert:perturbed. That ratio is a guess.
- **Supervisor thresholds:** chosen to look like an attentive operator; worth a sweep once a policy exists.
- **The "novel scalable method":** not built. Play data, the DART source and the dense labels are the raw materials for it.

#### Known gaps

- The expert servos on **privileged** state (the peg's real position) near the hole. The policy only sees images, and that difference is part of what the study measures.
- A peg lying on its side can't be recovered by anything scripted. Those scenes end as failures, and intervention data never covers them.
- Re-rendering matches live rendering to 1 gray level on the same machine. A different GPU or driver may differ more, so render and evaluate on the same box when you can.
- Training images went through AV1 video; eval images do not. The same gap exists on the real robot.
- Sim-to-real is not part of this setup. See `sim/README.md` for the actuator and camera calibration state.

#### Common errors and what they mean

<details>
<summary><b>"was generated with different settings" / "code: pool has …"</b></summary>

The pool was made with different settings or different sim code. Give a new `--out`. Extending would mix two kinds of episode in one pool.

</details>

<details>
<summary><b>"the rebuilt scene differs from the one generated (fingerprint …)"</b></summary>

Something that `reset(seed)` depends on changed between generating and rendering: task params, `domain_rand.py`, the scene builder, or the texture folders. Regenerate the pool.

</details>

<details>
<summary><b>"--policy flow needs transformers" / "'transformers' is required"</b></summary>

Run in `vla312`.

</details>

<details>
<summary><b>"not enough disk"</b></summary>

The render's probe estimate says the dataset will not fit. Choose a bigger disk for `--out`, fewer cameras, a smaller `--size`, or `GIAVA_VIDEO_GOP=10`.

</details>

<details>
<summary><b>"worker N died (exit code …) without reporting"</b></summary>

A worker was killed (out of memory?) or crashed. Rerun the same command: generate skips finished seeds, and render keeps finished shards.

</details>

<details>
<summary><b>Segfault right at start</b></summary>

The lerobot import-order trap: `torch` before `numpy`, `lerobot.policies.factory` before `lerobot.configs`. Every tool here already does this; a new script needs to as well.

</details>

<details>
<summary><b>Black or missing images in eval</b></summary>

MuJoCo renders with EGL on the GPU (`MUJOCO_GL=egl`). `CUDA_VISIBLE_DEVICES=""` also hides the GPU from EGL. Use `--gpus` to pick devices instead.

</details>
