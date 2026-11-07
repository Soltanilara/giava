"""LIBERO eval that records WHEN each goal condition first became true.

    MUJOCO_GL=egl python stage_eval.py --policy HuggingFaceVLA/smolvla_libero \\
        --suite libero_10 --tasks 2 3 9 --episodes 10 --out runs/stages_x
    python stage_eval.py --report runs/stages_x      # re-print a finished run

WHY.  lerobot-eval reports one bit per episode: did ALL goal conditions hold
at once.  A LIBERO task's goal is a conjunction in its .bddl file, e.g.

    (And (Turnon flat_stove_1) (On moka_pot_1 flat_stove_1_cook_region))

and each conjunct is a stage.  Knowing which ones the policy reached, and
when, is the stage-reach metric in the Recovery-Coverage plan (q_i), and the
signal a simulated intervener needs ("no new condition for T steps").

HOW.  It runs lerobot's own `rollout()` loop unchanged -- same env, same
pre/post-processors, same seeds as lerobot-eval -- and asks the LIBERO problem
to evaluate each goal predicate on its own (`_eval_predicate`, the function
`_check_success` loops over) once per step.  See StageTracker for where that
check has to sit.

ONE DELIBERATE DIFFERENCE FROM lerobot-eval: episode k always starts from
LIBERO init state k (the original LIBERO protocol).  lerobot-eval lets the
init state drift with earlier successes, so its per-episode results cannot
be paired across policies.  Overall rates should agree within noise.

Two traps the record handles:
  * A condition can be true at reset (the drawer in "...and close it" starts
    closed).  That is not progress, so `initially_true` is stored and such a
    condition only counts once it has been false and then true again.
  * A condition can be undone (mug placed, then knocked off).  `final` is its
    value at the last step, separate from `first_step`.

Output: <out>/episodes.jsonl (one line per episode) and <out>/config.json.
"""

## lerobot.policies.factory MUST be imported before lerobot.configs, or the
## process segfaults on this machine (see eval.py).
from lerobot.policies.factory import make_policy, make_pre_post_processors

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from lerobot.configs.policies import PreTrainedConfig
from lerobot.envs.configs import LiberoEnv as LiberoEnvConfig
from lerobot.envs.factory import make_env, make_env_pre_post_processors
from lerobot.scripts.lerobot_eval import rollout
from lerobot.utils.io_utils import write_video
from lerobot.utils.random_utils import set_seed


def libero_problem(vec_env):
    """The LIBERO problem object behind lerobot's wrappers.

    SyncVectorEnv -> lerobot LiberoEnv -> OffScreenRenderEnv (._env)
    -> the BDDL problem (.env), which owns parsed_problem and _eval_predicate.
    """
    return vec_env.envs[0]._env.env


def predicate_name(state):
    return " ".join(state)          # ['On', 'moka_pot_1', 'flat_stove_1_cook_region']


class StageTracker:
    """Evaluates every goal predicate once per env step.

    WHERE THE CHECK RUNS.  Not in the render_callback: on the step that
    succeeds, lerobot's LiberoEnv.step() calls self.reset() before returning
    (and gymnasium 0.29's SyncVectorEnv resets again), so a callback after the
    step sees the NEXT scene and never records the last condition.  Instead
    `hook()` wraps the OffScreenRenderEnv's check_success(), which
    LiberoEnv.step() calls exactly once per step, after physics and before
    any reset.  The render_callback is still used, for the post-reset
    snapshot (step -1) and for video frames.
    """

    def __init__(self, frames=None):
        self.frames = frames        # list to append rendered frames to, or None
        self.step = -1              # -1 = right after reset, before any action

    def hook(self, vec_env):
        offscreen = vec_env.envs[0]._env
        if getattr(offscreen, "_stage_tracker_hooked", False):
            offscreen._stage_tracker = self          # reuse the wrapper, new episode
            return
        original = offscreen.check_success

        def check_success():
            offscreen._stage_tracker.observe(offscreen.env)
            return original()

        offscreen.check_success = check_success
        offscreen._stage_tracker = self
        offscreen._stage_tracker_hooked = True

    def observe(self, problem):
        ## After the success step LiberoEnv resets, and LIBERO's
        ## reset_from_xml_string() calls check_success() too -- on the new
        ## scene.  All conditions true IS LIBERO's success test, so freeze there.
        if getattr(self, "succeeded", False):
            return
        goal = problem.parsed_problem["goal_state"]
        values = [bool(problem._eval_predicate(s)) for s in goal]
        if self.step >= 0 and all(values):
            self.succeeded = True
        if self.step == -1:
            self.names = [predicate_name(s) for s in goal]
            self.initially_true = values
            self.armed = [not v for v in values]   # must be false before it counts
            self.first_step = [None] * len(goal)
        else:
            for i, v in enumerate(values):
                if not v:
                    self.armed[i] = True
                elif self.armed[i] and self.first_step[i] is None:
                    self.first_step[i] = self.step
        self.final = values
        self.step += 1

    def __call__(self, vec_env):
        """render_callback: lerobot calls it after reset and after every step."""
        if self.step == -1:
            self.observe(libero_problem(vec_env))   # the scene as reset
        if self.frames is not None:
            self.frames.append(vec_env.envs[0].render())

    def record(self):
        return [{"predicate": n, "initially_true": it, "first_step": fs, "final": f}
                for n, it, fs, f in zip(self.names, self.initially_true,
                                        self.first_step, self.final)]


def load_policy(path, env_cfg, n_action_steps, device):
    cfg = PreTrainedConfig.from_pretrained(path)
    cfg.pretrained_path = path
    cfg.device = device
    if n_action_steps is not None:
        cfg.n_action_steps = n_action_steps
    policy = make_policy(cfg=cfg, env_cfg=env_cfg)
    policy.eval()
    pre, post = make_pre_post_processors(
        policy_cfg=cfg, pretrained_path=path,
        preprocessor_overrides={"device_processor": {"device": device}})
    return cfg, policy, pre, post


def run(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)     # SmolVLA samples noise per chunk; lerobot-eval seeds this too
    env_cfg = LiberoEnvConfig(task=args.suite, task_ids=args.tasks,
                              control_mode=args.control_mode)
    cfg, policy, pre, post = load_policy(args.policy, env_cfg,
                                         args.n_action_steps, args.device)
    env_pre, env_post = make_env_pre_post_processors(env_cfg=env_cfg, policy_cfg=cfg)

    (out / "config.json").write_text(json.dumps({
        **vars(args), "policy_n_action_steps": cfg.n_action_steps,
        "policy_chunk_size": getattr(cfg, "chunk_size", None),
        "started": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=2))

    envs = make_env(env_cfg, n_envs=1, use_async_envs=False)[args.suite]
    log = (out / "episodes.jsonl").open("a")
    for task_id, vec_env in sorted(envs.items()):
        libero_env = vec_env.envs[0]
        libero_env._ensure_env()            # built lazily; the hook needs it now
        task = libero_env.task_description
        for ep in range(args.episodes):
            frames = [] if ep < args.videos else None
            tracker = StageTracker(frames)
            tracker.hook(vec_env)
            ## Pin episode k to LIBERO init state k.  lerobot advances
            ## init_state_id on EVERY reset, including the automatic ones after
            ## a success (two of them), so under lerobot-eval which scene an
            ## episode gets depends on how the earlier episodes went, and two
            ## policies are not compared on the same scenes.
            libero_env.init_state_id = ep
            t0 = time.time()
            with torch.no_grad():
                data = rollout(env=vec_env, policy=policy,
                               env_preprocessor=env_pre, env_postprocessor=env_post,
                               preprocessor=pre, postprocessor=post,
                               seeds=[args.seed + ep], render_callback=tracker)
            rec = {
                "task_id": task_id, "task": task, "episode": ep,
                "init_state": ep, "seed": args.seed + ep,
                "success": bool(data["success"].any()),
                "steps": tracker.step,
                "max_steps": vec_env.envs[0]._max_episode_steps,
                "predicates": tracker.record(),
                "seconds": round(time.time() - t0, 1),
            }
            if frames:
                path = out / "videos" / f"task{task_id}_ep{ep:02d}.mp4"
                path.parent.mkdir(exist_ok=True)
                write_video(path, frames, fps=vec_env.metadata.get("render_fps", 30))
                rec["video"] = str(path)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            reached = sum(p["first_step"] is not None for p in rec["predicates"])
            print(f"task {task_id} ep {ep}: {'SUCCESS' if rec['success'] else 'fail   '} "
                  f"{reached}/{len(rec['predicates'])} conditions, "
                  f"{rec['steps']} steps, {rec['seconds']} s", flush=True)
        vec_env.close()
    log.close()
    report(out)


def report(out):
    recs = [json.loads(l) for l in (Path(out) / "episodes.jsonl").open() if l.strip()]
    by_task = defaultdict(list)
    for r in recs:
        by_task[r["task_id"]].append(r)
    total = sum(r["success"] for r in recs)
    print(f"\n{out}: {total}/{len(recs)} successes\n")
    ## Self-check: success means every condition held at once, so a successful
    ## episode whose final values are not all true means the tracker read the
    ## wrong scene (the bug the check_success hook exists to prevent).
    bad = [(r["task_id"], r["episode"]) for r in recs
           if r["success"] and not all(p["final"] for p in r["predicates"])]
    if bad:
        print(f"WARNING: {len(bad)} successful episodes with a false final "
              f"condition -- stage columns are untrustworthy: {bad[:10]}\n")
    for tid, rs in sorted(by_task.items()):
        n = len(rs)
        succ = sum(r["success"] for r in rs)
        timeouts = sum(r["steps"] >= r["max_steps"] for r in rs)
        print(f"task {tid}  {succ}/{n} success  ({timeouts} hit the step limit)  {rs[0]['task']}")
        for i, p in enumerate(rs[0]["predicates"]):
            hit = [r["predicates"][i]["first_step"] for r in rs
                   if r["predicates"][i]["first_step"] is not None]
            kept = sum(r["predicates"][i]["final"] for r in rs)
            when = f"median step {int(np.median(hit))}" if hit else ""
            init = "  (true at reset)" if p["initially_true"] else ""
            print(f"    {p['predicate']:55} reached {len(hit):2}/{n}  "
                  f"held at end {kept:2}/{n}  {when}{init}")
        ## Exactly-one-of-two is where a 2-stage task gets stuck.  A condition
        ## true at reset counts here only if it still held at the end (the
        ## stove in "put both moka pots on the stove" starts on).
        k = len(rs[0]["predicates"])
        def satisfied(q):
            return q["first_step"] is not None or (q["initially_true"] and q["final"])
        hist = [sum(1 for r in rs if sum(map(satisfied, r["predicates"])) == j)
                for j in range(k + 1)]
        print(f"    episodes satisfying 0..{k} conditions: {hist}\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--policy", help="hub id or local pretrained_model dir")
    ap.add_argument("--suite", default="libero_10")
    ap.add_argument("--tasks", type=int, nargs="*", default=None,
                    help="task ids (default: all in the suite)")
    ap.add_argument("--episodes", type=int, default=10, help="per task")
    ap.add_argument("--n-action-steps", type=int, default=None,
                    help="override the checkpoint's value")
    ap.add_argument("--control-mode", default="relative", choices=["relative", "absolute"])
    ap.add_argument("--seed", type=int, default=1000, help="lerobot-eval's default")
    ap.add_argument("--videos", type=int, default=0, help="save the first N episodes per task")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out")
    ap.add_argument("--report", metavar="DIR", help="only print the summary of a finished run")
    args = ap.parse_args()
    if args.report:
        report(args.report)
    else:
        run(args)


if __name__ == "__main__":
    main()
