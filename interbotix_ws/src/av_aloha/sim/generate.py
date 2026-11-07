"""Generate a trajectory pool: simulate episodes, store physics + labels.

    python sim/generate.py --source expert    --n 10000 --out <pool>          # clean demos
    python sim/generate.py --source perturbed --n 2000  --out <pool>          # DART corrections
    python sim/generate.py --source play      --n 2000  --out <pool>          # scripted play
    python sim/generate.py --source policy    --n 200   --out <pool> \
        --checkpoint <ckpt>/pretrained_model --intervene oracle                # policy + takeovers

No images are made here (except for --source policy, which has to show the
policy its cameras).  render_dataset.py turns a pool into a LeRobot
dataset; see trajectory.py for why the two are separate and for the pool
layout.

SOURCES
=======
  expert     PegExpert, `--style clean` (default: same speed and heights
             every episode, only the scene changes -- Ian's "start with
             consistent data") or `--style random`
  perturbed  PegExpert + tasks/perturb.Perturber: pushes and slips, label =
             what the expert wanted (DART).  Correction data without a policy
  play       tasks/play.PlayAgent: random primitives with instructions
  policy     a trained checkpoint drives through data_collection's
             PolicyDriver (the real rollout path); tasks/supervisor decides
             when the expert takes over.  --handback none: the expert
             finishes the episode (RaC-style "terminate"); --handback
             recovered: control goes back to the policy once the expert has
             the peg in hand again or has re-centred over the hole

The same seed gives the same scene in every pool (peg/block poses and
domain-rand draw come from reset(seed)), so pools from different sources
are paired scene by scene.

RESUMING.  Re-run the same command: finished seeds are skipped.  pool.json
pins the settings, and a run with different ones is refused.
"""

from __future__ import annotations

## torch BEFORE numpy: see sysid/trials.py
import torch  # noqa: F401

import argparse
import multiprocessing as mp
import os
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")

import _giava_paths  # noqa: F401
import trajectory as TR
from procs import get_or_dead

HERE = Path(__file__).resolve().parent
SOURCES = ("expert", "perturbed", "play", "policy")

## the settings that define what an episode IS; extending a pool with
## different values is refused
POOL_KEYS = ("source", "task", "task_params", "dr", "style", "control_hz", "max_seconds",
             "perturb", "play", "policy", "camera_set", "code")


# ---------------------------------------------------------------------- #
def build_sim(cfg: Dict, render: bool = False, image_size=None):
    """The sim for a pool: the SAME constructor generate, render_dataset and
    eval_policy all use, so the model -- and therefore every random draw in
    reset(seed) -- is identical between them.  The model always carries the
    full camera set; which cameras are rendered is chosen per call."""
    import cameras as C
    from domain_rand import DomainRandomizer
    from sim_env import GiavaSim
    from tasks.peg_insertion import PegInsertion
    task = PegInsertion(**cfg["task_params"])
    sim = GiavaSim(task=task, camera_names=list(cfg.get("camera_set") or C.DEFAULT_SET),
                   control_hz=cfg["control_hz"], render=render,
                   domain_rand=DomainRandomizer(cfg["dr"]), image_size=image_size)
    return sim, task


def ee_pose(sim):
    import mujoco
    b = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_BODY, "right_gripper_base")
    return np.concatenate([sim.data.xquat[b], sim.data.xpos[b]]).astype(np.float32)   # qw qx qy qz x y z


class _PolicyPhase:
    """Stands in for the expert in the labeller while the policy drives."""
    phase = "policy"

    def __init__(self, gripper):
        self.gripper = gripper


# ---------------------------------------------------------------------- #
class Worker:
    def __init__(self, cfg: Dict, args):
        from tasks.labels import Labeler
        from tasks.peg_insertion import StageTracker
        self.cfg, self.args = cfg, args
        pol = cfg["policy"]
        self.driver = None
        image_size = None
        if cfg["source"] == "policy":
            image_size = tuple(pol["image_size"])
        self.sim, self.task = build_sim(cfg, render=cfg["source"] == "policy", image_size=image_size)
        self.labeler = Labeler(self.task)
        self.stages = StageTracker(self.task)
        if cfg["source"] == "policy":
            from policy_driver import PolicyDriver
            self.driver = PolicyDriver(pol["checkpoint"], mode="right", arm_names=["right"],
                                       device=args.device, task_string=self.task.instruction,
                                       n_action_steps=pol.get("n_action_steps"))
            self.cameras = self.driver.cameras
            self.sim.render_names = self.cameras

    def run(self, seed: int):
        from tasks.expert import PegExpert
        from tasks.perturb import Perturber
        from tasks.play import PlayAgent
        from tasks.supervisor import Supervisor
        cfg, sim, task = self.cfg, self.sim, self.task
        t0 = time.time()
        rng = np.random.default_rng([seed, 7])          # controller randomness, apart from the scene's
        obs = sim.reset(seed=seed)
        fingerprint = sim.fingerprint()
        src = cfg["source"]
        perturber = Perturber(np.random.default_rng([seed, 11]), **cfg["perturb"]) if src == "perturbed" else None
        if src == "play":
            expert = PlayAgent(sim, task, rng, style=cfg["style"], **cfg["play"])
        else:
            expert = PegExpert(sim, task, rng, style=cfg["style"], perturber=perturber)
        self.labeler.reset()
        self.stages.reset()
        supervisor = None
        if self.driver is not None:
            self.driver.reset()
            supervisor = Supervisor(task, **cfg["policy"]["supervisor"])
            supervisor.reset()
        controller = "policy" if self.driver is not None else "expert"
        interventions: List[Dict] = []
        last_cmd = np.concatenate([obs["privileged"]["q_true"], [0.0]])

        rows = {k: [] for k in TR.FRAME_KEYS}
        labels = []
        n_ticks = int(cfg["max_seconds"] * cfg["control_hz"])
        hold_success = int(1.0 * cfg["control_hz"])
        end_reason = "timeout"
        for k in range(n_ticks):
            P = obs["privileged"]
            stage = self.stages.update(P, k)
            ## the supervisor watches every tick (its stuck / stall timers
            ## must not freeze while the expert drives), but only acts on
            ## the policy's ticks
            why = None
            if supervisor is not None and cfg["policy"]["intervene"] == "oracle":
                why = supervisor.check(P, k, stage, sim.control_dt)
            if controller == "policy":
                if why is not None:
                    expert.takeover(obs, last_cmd)
                    supervisor.handoff(k)
                    interventions.append({"tick": k, "reason": why, "handback_tick": None})
                    controller = "expert"
                    if expert.done:                      # unrecoverable: nothing to take over
                        end_reason = "unrecoverable"
                        break
            elif (self.driver is not None and cfg["policy"]["handback"] == "recovered"
                  and interventions and interventions[-1]["handback_tick"] is None
                  ## recovered = the expert has had the arm for at least 1 s,
                  ## has the peg in hand and is carrying it (after a re-grasp)
                  ## or pushing it in (after a re-centre), and nothing would
                  ## trigger a takeover right now.  Without these the arm can
                  ## ping-pong between the two every tick.
                  and k - interventions[-1]["tick"] >= int(cfg["control_hz"])
                  and expert.phase in ("transport", "insert") and P["grasped"]
                  and why in (None, "stalled")):
                interventions[-1]["handback_tick"] = k
                supervisor.handoff(k)
                self.driver.reset()                      # its queued chunk is stale
                controller = "policy"

            if controller == "policy":
                frames = {c: obs["images"][c] for c in self.cameras}
                a, why_none = self.driver.act(obs["state"], frames)
                if a is None:
                    raise RuntimeError(f"policy returned no action: {why_none}")
                label = np.asarray(a, np.float64)
                executed = label
                perturbed = False
                lab = self.labeler(obs, _PolicyPhase(float(label[6])))
            else:
                label = expert.act(obs)
                executed = expert.executed
                perturbed = expert.perturbed
                lab = self.labeler(obs, expert)
            lab.update(controller=controller, perturbed=bool(perturbed), stage=stage)
            if src == "play":
                lab.update(primitive=expert.primitive, instruction=expert.primitive_text)

            rows["qpos"].append(sim.data.qpos.copy())
            rows["state"].append(obs["state"])
            rows["velocity"].append(obs["velocity"])
            rows["effort"].append(obs["effort"])
            rows["action"].append(label)
            rows["action_executed"].append(executed)
            rows["ee_pose"].append(ee_pose(sim))
            rows["env_state"].append(task.env_state(sim))
            rows["time"].append(obs["time"])
            rows["controller"].append(TR.CONTROLLERS.index(controller))
            rows["perturbed"].append(perturbed)
            labels.append(lab)

            last_cmd = np.asarray(executed, float)
            obs = sim.step(executed, render=self.driver is not None)
            if controller == "expert" and expert.done:
                end_reason = "expert_done"
                break
            if self.driver is not None and controller == "policy" and self.stages.success_streak >= hold_success:
                end_reason = "success_held"
                break

        P = obs["privileged"]
        self.stages.update(P, len(labels))
        record = {
            "source": src, "success": bool(P["success"]), "end_reason": end_reason,
            "events": expert.events, "retries": expert.retries, "regrasps": expert.regrasps,
            "style": vars(expert.style), "domain_rand": sim.dr.describe(),
            "poses": [np.asarray(x).tolist() for x in task.last_poses],
            "fingerprint": fingerprint, "stage_first_tick": self.stages.first_tick,
            "final": {"insert_depth_mm": round(P["insert_depth_m"] * 1000, 2),
                      "xy_err_mm": np.round(P["peg_hole_xy_m"] * 1000, 2).tolist(),
                      "peg_tilt_deg": round(P["peg_tilt_deg"], 2), "peg_fallen": P["peg_fallen"]},
            "n_perturbed": int(np.sum(rows["perturbed"])),
            "n_policy": int(np.sum(np.asarray(rows["controller"]) == 1)),
            "interventions": interventions,
            "wall_s": round(time.time() - t0, 2),
        }
        if perturber is not None:
            record["perturbations"] = perturber.describe()
        if src == "play":
            record["play_history"] = expert.history
        return TR.save_episode(Path(self.args.out), seed, rows, labels, record)


def _worker_main(worker_id: int, seeds: List[int], cfg: Dict, args, q):
    if args.gpus:
        gpu = args.gpus[worker_id % len(args.gpus)]
        os.environ["MUJOCO_EGL_DEVICE_ID"] = str(gpu)
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    import traceback
    try:
        w = Worker(cfg, args)
    except BaseException:
        q.put(("error", f"worker {worker_id} start-up", traceback.format_exc()))
        q.put(("exit", worker_id, None))
        return
    for s in seeds:
        try:
            q.put(("ok", s, w.run(s)))
        except Exception:                                # report, keep going
            q.put(("error", s, traceback.format_exc()))
    q.put(("exit", worker_id, None))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, choices=SOURCES)
    ap.add_argument("--n", type=int, required=True, help="episodes in the pool (seeds seed-start .. +n-1)")
    ap.add_argument("--out", type=Path, required=True, help="pool directory")
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--workers", type=int, default=max(1, min(16, (os.cpu_count() or 2) // 2)))
    ap.add_argument("--gpus", type=int, nargs="*", default=None,
                    help="spread workers over these GPUs (rendering / policy)")
    ap.add_argument("--dr", default="light", choices=["none", "light", "full"],
                    help="light: real textures, small jitter (the first sweep). full: for sim-to-real")
    ap.add_argument("--style", default="clean", choices=["clean", "random"])
    ap.add_argument("--clearance", type=float, default=0.002)
    ap.add_argument("--max-seconds", type=float, default=None,
                    help="episode cap (default 45 s; 90 s for play, which chains up to 7 primitives)")
    ## perturbed
    ap.add_argument("--p-push", type=float, default=0.8)
    ap.add_argument("--p-slip", type=float, default=0.25)
    ap.add_argument("--max-pushes", type=int, default=2)
    ## play
    ap.add_argument("--p-finish-task", type=float, default=0.5)
    ## policy
    ap.add_argument("--checkpoint", default=None, help=".../checkpoints/<step>/pretrained_model")
    ap.add_argument("--n-action-steps", type=int, default=None)
    ap.add_argument("--intervene", default="oracle", choices=["oracle", "none"])
    ap.add_argument("--handback", default="none", choices=["none", "recovered"])
    ap.add_argument("--stall-s", type=float, default=8.0)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    if args.max_seconds is None:
        args.max_seconds = 90.0 if args.source == "play" else 45.0
    if args.seed_start < 0 or args.seed_start + args.n > TR.VAL_SEED_BASE:
        raise SystemExit(f"training pools use seeds 0..{TR.VAL_SEED_BASE - 1}; the rest are eval scenes")

    import cameras as C
    from tasks.peg_insertion import PegInsertion
    task_params = {k: v for k, v in vars(PegInsertion(clearance=args.clearance)).items()
                   if not k.startswith("_")}
    policy_cfg = None
    if args.source == "policy":
        if not args.checkpoint:
            raise SystemExit("--source policy needs --checkpoint")
        import json
        pc = json.loads((Path(args.checkpoint) / "config.json").read_text())
        shapes = {k: v["shape"] for k, v in pc["input_features"].items() if k.startswith("observation.images.")}
        if not shapes:
            raise SystemExit("this checkpoint has no camera inputs")
        hw = {tuple(s[1:]) for s in shapes.values()}
        if len(hw) != 1:
            raise SystemExit(f"cameras at different sizes: {shapes}")
        policy_cfg = {"checkpoint": str(Path(args.checkpoint).resolve()), "image_size": list(hw.pop()),
                      "n_action_steps": args.n_action_steps, "intervene": args.intervene,
                      "handback": args.handback, "supervisor": {"stall_s": args.stall_s}}
        if args.workers > 4:
            print(f"[generate] --source policy: {args.workers} workers each load the policy; capping at 4")
            args.workers = 4
    cfg = {
        "source": args.source, "task": "peg_insertion", "task_params": task_params, "dr": args.dr,
        "style": args.style, "control_hz": 50.0, "max_seconds": args.max_seconds,
        "camera_set": list(C.DEFAULT_SET),
        "perturb": ({"p_push": args.p_push, "p_slip": args.p_slip, "max_pushes": args.max_pushes}
                    if args.source == "perturbed" else None),
        "play": {"p_finish_task": args.p_finish_task} if args.source == "play" else None,
        "policy": policy_cfg,
        ## the sim code + params that produce an episode (trajectory.code_fingerprint)
        "code": TR.code_fingerprint(),
        "git": TR.git_describe(), "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    cfg = TR.write_or_check_pool_config(args.out, cfg, POOL_KEYS)

    seeds = [s for s in range(args.seed_start, args.seed_start + args.n)
             if TR.load_record(args.out, s) is None]
    have = args.n - len(seeds)
    print(f"[generate] {args.source} -> {args.out}: {have} of {args.n} already done, {len(seeds)} to go, "
          f"{args.workers} workers")
    if not seeds:
        return summarize(args.out)

    t0 = time.time()
    n_ok = n_done = n_err = 0
    if args.workers <= 1:
        w = Worker(cfg, args)
        for s in seeds:
            rec = w.run(s)
            n_done += 1
            n_ok += rec["success"]
            _progress(rec, n_done, n_ok, len(seeds), t0)
    else:
        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        procs = [ctx.Process(target=_worker_main, args=(i, seeds[i::args.workers], cfg, args, q), daemon=True)
                 for i in range(args.workers)]
        for p in procs:
            p.start()
        exited = set()
        while len(exited) < len(procs):
            msg = get_or_dead(q, procs, exited, 'generate')
            if msg is None:
                n_err += 1
                continue
            kind, s, payload = msg
            if kind == "exit":
                exited.add(s)
            elif kind == "error":
                n_err += 1
                print(f"[generate] seed {s} FAILED:\n{payload}", flush=True)
            else:
                n_done += 1
                n_ok += payload["success"]
                _progress(payload, n_done, n_ok, len(seeds), t0)
        for p in procs:
            p.join()
    if n_err:
        print(f"[generate] {n_err} episode(s) raised; re-run the same command to retry them")
    summarize(args.out)
    if n_err:
        raise SystemExit(1)


def _progress(rec, n_done, n_ok, n_total, t0):
    el = time.time() - t0
    if n_done <= 3 or n_done % 50 == 0 or n_done == n_total:
        eta = el / n_done * (n_total - n_done)
        print(f"[generate] {n_done}/{n_total}  seed {rec['seed']}  {'OK  ' if rec['success'] else 'FAIL'} "
              f"{rec['n_frames'] / 50:5.1f} s  events={rec['events'][:6]}  "
              f"({n_ok}/{n_done} ok, {el / 60:.1f} min, eta {eta / 60:.1f} min)", flush=True)


def summarize(pool: Path):
    from collections import Counter
    recs = list(TR.iter_records(pool))
    if not recs:
        print("[generate] pool is empty")
        return
    ev = Counter(e for r in recs for e in r["events"])
    ends = Counter(r["end_reason"] for r in recs)
    frames = sum(r["n_frames"] for r in recs)
    print(f"[generate] pool {pool}: {len(recs)} episodes, {sum(r['success'] for r in recs)} successful, "
          f"{frames} frames ({frames / 50 / 3600:.1f} h of robot time)")
    print(f"           end: {dict(ends)}")
    print(f"           events: {dict(ev.most_common(12))}")
    iv = Counter(i["reason"] for r in recs for i in r.get("interventions", []))
    if iv:
        print(f"           interventions: {dict(iv)}")


if __name__ == "__main__":
    main()
