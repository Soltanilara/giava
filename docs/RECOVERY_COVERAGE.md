# Recovery–Coverage study (with Kai)

Started 2026-10-11. Source material: Kai's `Recover-Coverage.pptx` (13 slides) and
RaC (Hu et al., arXiv 2509.07953).

## The question, in one paragraph

On a long-horizon task with stages z1 → … → zH, the chance of ever reaching stage
i is q_i = ∏_{j<i} p_j. On-policy rollouts only produce experience for stages the
policy reaches, so a weak early stage starves every later one (Kai's slide 3: p1
0.9 → 0.7 drops q4 from 0.73 to 0.57). Human help fixes coverage but contaminates
credit. RaC's answer (**terminate after the intervention**, train only on human
transitions) keeps the data clean but throws away the downstream coverage the
rescue bought. Kai's proposal is to measure that trade-off over learning rounds
k = 0..K at a fixed physical-interaction budget B per round, for:

| | collection | trained on (my reading — confirm with Kai) |
|---|---|---|
| **A** pure on-policy | policy runs, nobody touches it | base + autonomous successes |
| **B** terminate-after-recovery (RaC) | take over, recover + correct, **episode ends** | base + human segments + untouched successes |
| **C** recover-and-continue | take over, hand back, **policy finishes** | base + human segments + post-handback policy frames of successful episodes |
| **D** (optional) current DAgger | same collection as C | base + whole episodes (what `--dagger-from` does today) |

C and D use the same collected episodes and differ only in the dataset builder.
That saves a full condition's worth of robot time.

Metrics (slide 12): autonomous success, assisted success, stage reach, assisted
stage reach. `analysis/stage_funnel.py` prints stage reach and p_j per checkpoint;
`--include-assisted` gives the assisted version.

## What the existing rollouts already say (Kai's "is this real?" question)

`python analysis/stage_funnel.py`, 652 hand-scored rollouts, autonomous only:

- **Flower transfer:** the bottleneck is grasp, the second stage. p_grasp is 0.44–0.78
  across the ten ACT variants; every stage after it is 0.83–1.00. Early failure
  with easy later stages means starvation exists but costs little here. This is a
  good task for **plumbing**, but a weak test of the hypothesis.
- **Shape sorter (cube):** the bottleneck is the **last** stage. p_insert is
  0.18–0.56, and it is reached only 72–90% of the time. This is the shape the
  hypothesis needs.
- Suggestive, not evidence: across the cube HG-DAgger rounds, p_grasp went
  0.79 → 0.92 → 0.94 while p_insert went 0.39 → 0.18 → 0.20 (n = 32 / 13 / 20,
  separate sessions, whole-episode aggregation with 56% policy frames). That is
  the direction Kai's credit-contamination argument predicts, but session drift on
  this rig is larger than these gaps (8/17 vs 4/17 on identical scenes).

## Real-robot track

**Task: chained shape sorter.** Insert two pieces (cube, then triangle) in one
episode, fixed order. Stages: grasp₁, insert₁, grasp₂, insert₂. Insertion is the
known hard stage (p ≈ 0.3), so q(grasp₂) ≈ 0.3 under A and under B: the second
piece is starved by construction, and C is the only condition that sees it. Add
the flower as a third piece only if two pieces turn out too easy. ACT can learn a
fixed order: which pieces remain on the table tells it where it is. 50–100 demos
for round 0.

**Pilot first on flower transfer.** It has 128 demos and checkpoints at 40–70%, so
one A/B/C round there tests the recorder changes and the builder before spending
new-task time.

**Budget B:** fixed robot time per round per condition (e.g. 30 min of policy +
human control). Count frames, not episodes: B terminates early, so it gets more
episodes for the same time, and that is part of the comparison.

**Training per round:** fine-tune round k−1's checkpoint on the aggregate (20–30k
steps) rather than retrain from scratch, or 3 conditions × K rounds of 100k-step
ACT runs costs about 4–5 GPU-days. Keep the step count identical across conditions.

**Evaluation:** every condition's round-k checkpoint on the **same scene list in
the same session**, interleaved. `rollout_policy.py --checkpoint-b` handles two
policies. Three need either a round-robin extension or pairwise sessions. Do not
compare across days.

## Recorder spec (Devi implements in `data_collection.py`)

Everything goes in a **sidecar**, not the LeRobot schema, for the same reason as
the comment at the `dagger_human_frames` counter: a new feature makes the episodes
unpoolable with the 138+ already recorded.

1. **Per-frame control record** → `meta/control/episode_{idx:06d}.npz`, written
   right after `save_episode_async` returns `saved_idx` (next to
   `write_episode_robustness`):
   - `human` uint8[T]: bitmask of arms the operator holds (left=1, right=2,
     middle=4), appended at the same place `dagger_human_frames` is counted, so
     row i ↔ dataset frame i.
   - `phase` int8[T]: 0 policy, 1 recovery, 2 correction. A takeover starts in
     1; one key (suggest `k`) switches to 2 (RaC rule 1: recovery = back to a
     familiar state, correction = finish the current stage). If `k` is never
     pressed the builder treats 1 and 2 alike, so it is optional while learning.
   - `stage_marks` int[]: frame indices where a stage was completed. One key
     (suggest `m`) appends the current frame index and prints
     `stage 2 done @ frame 812`. A second person at the keyboard can press it
     while the operator holds the controllers.
   - Reset all three on `r`, `d`, and after save.
2. **`--on-release {continue,pause}`** (default `continue` = today's behaviour,
   condition C). With `pause` (condition B), in the handoff block where `_lost`
   is non-empty and `_human_now` is empty, set `dagger_play = False` and print
   that the intervention is over and to save. The episode then ends there.
   No auto-save: the operator still types `ss`/`sf`.
3. **`--condition A|B|C` and `--round k`**, written into the robustness `extra`
   with the checkpoint path, `n_takeovers`, and `first_takeover_frame`. The builder
   selects on these. Condition A is just `--policy` with nobody taking over. Any
   episode where someone does take over in A gets `n_takeovers > 0` and is
   excluded from A automatically.

## Sim track (LIBERO-Long)

- Env `libero312` (a clone of `vla312` plus `hf-libero`; `~/.libero/config.yaml`
  written). Run evals through `av_aloha/libero/eval.py`, which is `lerobot-eval`
  with the import order that does not segfault.
- LIBERO-10 tasks have **two goal predicates each** (e.g. `Turnon stove` ∧
  `On moka_pot stove`), so per-predicate checks give a 2-stage label for free.
  That is short for a "long-horizon" claim. Finer stages need extra predicates
  such as a grasp check.
- No human in sim, so the intervener is a **stronger policy**:
  `lerobot/pi05_libero_finetuned` (96% on LIBERO-10) takes over when no predicate
  makes progress for T steps. Sim can also test Kai's "reset directly to a late
  state" row, which the real rig cannot, by restoring saved sim states.
- Student: SmolVLA from `smolvla_base`, trained on a few demos of 1–2 tasks so
  round 0 sits around 30–50%. The public `smolvla_libero` (~50% on LIBERO-10 in
  reproductions) is the baseline and a sanity check for the eval loop.
- Published LIBERO-10 numbers are saturated (π0.5 92–96%), so sim is useful as a
  controlled testbed for the A/B/C loop, not as a leaderboard.

## Sim baseline: SmolVLA on LIBERO-Long (2026-10-16)

`HuggingFaceVLA/smolvla_libero`, 10 scenes × 10 tasks, run with
`av_aloha/libero/stage_eval.py` (episode k always starts from init state k, so
runs pair scene for scene). Outputs are in `~/giava/libero_runs/stages_smolvla_nas*`.

| actions executed per plan (`n_action_steps`) | 1 (as shipped) | 5 | 10 | 25 |
|---|---|---|---|---|
| success | 25/61 so far | 39/100 | 40/100 | 24/100 |

- 1, 5 and 10 are indistinguishable when paired by scene (25/61 each on the
  shared scenes; 5 vs 10 differ on 21 scenes, split 10/11). Only 25 is worse.
- **The gap to the published ~52–55% is not a wiring bug.** Normalization stats
  equal the training data's, reset states are in distribution, and image
  orientation matches the dataset. The 52–55% figures are other groups' retrained
  models, and this checkpoint's card states no expected score. Run-to-run noise is
  large: the same task and setting went 9/10 and 4/10 on different scenes.
- Per-stage, the failures are spread across first and second stages (e.g. task 2:
  stove 10/10, pot 4/10; task 0: soup 6/10, sauce 1/10; task 4: 0–2/10 on both).
  A roughly 40% student that fails at different stages is a usable round-0 policy for
  the A/B/C loop.
- Run-to-run: lerobot-eval lets the init state for episode k drift with earlier
  successes (each success triggers extra resets), so its per-episode results
  can't be paired across policies. Use stage_eval for any comparison.

## Open questions for Kai

1. Condition C's training set: human segments plus the post-handback policy
   frames? Or human segments only, with continuation used just to *reach*
   later stages? These are different experiments.
2. RaC trains only on human transitions plus fully autonomous successes. Should
   B's untouched failures be dropped too (RaC does), or kept as negatives for a
   critic later?
3. What is B (the budget): wall-clock time, frames, or human-effort frames?
4. Is the real comparison one task × 3 conditions × K = 3 rounds acceptable
   for a go/no-go, given the rig's session-to-session noise?
