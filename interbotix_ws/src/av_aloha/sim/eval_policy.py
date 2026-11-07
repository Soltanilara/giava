"""Evaluate a trained checkpoint in the sim on held-out scenes.

    python sim/eval_policy.py --checkpoint <run>/checkpoints/last/pretrained_model --split val --episodes 100
    python sim/eval_policy.py --checkpoint ... --split test --episodes 200 --videos 6
    python sim/eval_policy.py --compare <evalA> <evalB>        # paired: same scenes, both policies

WHAT IT MATCHES TO TRAINING, AUTOMATICALLY
==========================================
The checkpoint's train_config.json names its dataset; that dataset's
sim_config.json says how the sim was set up (task params, clearance,
domain-rand level) and which cameras at which size were rendered.  This
script rebuilds exactly that sim (generate.build_sim), renders the same
cameras at the same size through the same image pipeline, and refuses to
run if the checkpoint's inputs disagree with the dataset.  The policy runs
through data_collection/policy_driver.PolicyDriver -- the code the real
rollouts use -- so a sim number and a rig number exercise the same path.

SCENES
======
Episode i uses seed SPLIT_BASE + i (trajectory.SPLITS): `val` for choosing
checkpoints / settings, `test` for the number that gets reported.  No
training pool can contain these seeds (generate.py refuses them; this
checks again).  Every policy evaluated on a split sees the same scenes in
the same order, so two results are PAIRED -- use --compare, which counts
the scenes where they disagree.  The rollout-eval-reproducibility lesson
(same checkpoint 8/17 vs 4/17 a day apart on the rig) is why pairing
matters.

WHAT IS RECORDED (per episode, results.jsonl)
    success   the peg held in the hole (tasks/peg_insertion success) for 1 s
    stage     furthest of grasped / lifted / over_hole / entered / success,
              and the tick each was first reached -- where episodes die
    final     insert depth, xy error, tilt, peg fallen
summary.json: success rate with a Wilson 95 % interval and the stage funnel.
"""

from __future__ import annotations

## torch BEFORE numpy: see sysid/trials.py
import torch  # noqa: F401

import argparse
import json
import math
import multiprocessing as mp
import os
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")

import _giava_paths  # noqa: F401
import trajectory as TR
from procs import get_or_dead


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def resolve_setup(checkpoint: Path, dataset: Path = None) -> Dict:
    """Everything the eval sim must match, from the checkpoint + its dataset."""
    cfg = json.loads((checkpoint / "config.json").read_text())
    if dataset is None:
        tc = checkpoint / "train_config.json"
        if not tc.exists():
            raise SystemExit(f"no train_config.json in {checkpoint}; pass --dataset")
        dataset = Path(json.loads(tc.read_text())["dataset"]["root"])
    sc_path = dataset / "sim_config.json"
    if not sc_path.exists():
        raise SystemExit(f"{dataset} has no sim_config.json -- not a render_dataset.py dataset")
    sc = json.loads(sc_path.read_text())
    pools = list(sc["pools"].values())
    keys = ("task_params", "dr", "control_hz", "camera_set")
    sims = {json.dumps({k: p[k] for k in keys}, sort_keys=True) for p in pools}
    if len(sims) != 1:
        raise SystemExit(f"{dataset} mixes pools with different sim settings; evaluate with --pool-config")
    img = {k.removeprefix("observation.images."): tuple(v["shape"][1:])
           for k, v in cfg["input_features"].items() if k.startswith("observation.images.")}
    if sorted(img) != sorted(sc["cameras"]):
        raise SystemExit(f"checkpoint cameras {sorted(img)} != dataset cameras {sorted(sc['cameras'])}")
    if {tuple(sc["image_size"])} != set(img.values()):
        raise SystemExit(f"checkpoint image sizes {set(img.values())} != dataset {sc['image_size']}")
    train_seeds = {s for v in sc.get("train_seeds", {}).values() for s in v}
    return {"pool_cfg": pools[0], "cameras": sorted(img), "image_size": tuple(sc["image_size"]),
            "dataset": str(dataset), "train_seeds": train_seeds, "policy_type": cfg.get("type")}


# ---------------------------------------------------------------------- #
class Evaluator:
    def __init__(self, checkpoint: Path, setup: Dict, args):
        from generate import build_sim
        from policy_driver import PolicyDriver
        from tasks.peg_insertion import StageTracker
        self.args, self.setup = args, setup
        self.sim, self.task = build_sim(setup["pool_cfg"], render=True, image_size=setup["image_size"])
        self.driver = PolicyDriver(str(checkpoint), mode="right", arm_names=["right"], device=args.device,
                                   task_string=self.task.instruction, n_action_steps=args.n_action_steps)
        if sorted(self.driver.cameras) != setup["cameras"]:
            raise SystemExit(f"driver cameras {self.driver.cameras} != {setup['cameras']}")
        self.sim.render_names = self.driver.cameras
        self.stages = StageTracker(self.task)

    def run(self, seed: int, video_path: Path = None) -> Dict:
        sim, args = self.sim, self.args
        t0 = time.time()
        obs = sim.reset(seed=seed)
        self.driver.reset()
        self.stages.reset()
        hz = self.setup["pool_cfg"]["control_hz"]
        n_ticks = int(args.max_seconds * hz)
        writer = None
        t_inf = []
        end = "timeout"
        for k in range(n_ticks):
            self.stages.update(obs["privileged"], k)
            if self.stages.success_streak >= int(hz):
                end = "success_held"
                break
            if obs["privileged"]["peg_fallen"]:
                end = "peg_fallen"
                break
            frames = {c: obs["images"][c] for c in self.driver.cameras}
            if video_path is not None:
                writer = _write_video_frame(writer, video_path, frames, hz)
            ti = time.time()
            a, why = self.driver.act(obs["state"], frames)
            t_inf.append(time.time() - ti)
            if a is None:
                raise RuntimeError(f"policy returned no action: {why}")
            obs = sim.step(a)
        if writer is not None:
            writer.release()
        P = obs["privileged"]
        self.stages.update(P, k)
        return {
            "seed": seed, "success": end == "success_held", "end": end, "ticks": k,
            "stage": self.stages.furthest(), "stage_first_tick": self.stages.first_tick,
            "final": {"insert_depth_mm": round(P["insert_depth_m"] * 1000, 2),
                      "xy_err_mm": np.round(P["peg_hole_xy_m"] * 1000, 2).tolist(),
                      "peg_tilt_deg": round(P["peg_tilt_deg"], 2), "peg_fallen": P["peg_fallen"]},
            "infer_ms_p50": round(1000 * float(np.median(t_inf)), 2) if t_inf else None,
            "wall_s": round(time.time() - t0, 1),
        }


def _write_video_frame(writer, path, frames, fps):
    import cv2
    tile = np.concatenate([frames[c] for c in sorted(frames)], axis=1)
    if writer is None:
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (tile.shape[1], tile.shape[0]))
    writer.write(cv2.cvtColor(tile, cv2.COLOR_RGB2BGR))
    return writer


def _worker(i, seeds, checkpoint, setup, args, out_dir, q):
    if args.gpus:
        g = args.gpus[i % len(args.gpus)]
        os.environ["MUJOCO_EGL_DEVICE_ID"] = str(g)
        os.environ["CUDA_VISIBLE_DEVICES"] = str(g)
    try:
        ev = Evaluator(checkpoint, setup, args)
        for j, s in seeds:
            vid = out_dir / "videos" / f"ep{j:04d}_seed{s}.mp4" if j < args.videos else None
            q.put(("ok", j, ev.run(s, vid)))
    except BaseException:
        import traceback
        q.put(("error", i, traceback.format_exc()))
    q.put(("exit", i, None))


def summarize(results: List[Dict]) -> Dict:
    from tasks.peg_insertion import STAGES
    n = len(results)
    k = sum(r["success"] for r in results)
    lo, hi = wilson(k, n)
    funnel = {s: sum(r["stage_first_tick"][s] is not None for r in results) for s in STAGES}
    return {"episodes": n, "successes": k, "success_rate": k / n if n else 0.0,
            "wilson95": [round(lo, 4), round(hi, 4)], "funnel": funnel,
            "end": dict(Counter(r["end"] for r in results)),
            "mean_ticks_success": (float(np.mean([r["ticks"] for r in results if r["success"]])) if k else None)}


def compare(a: Path, b: Path):
    """Paired comparison of two evals on the same split: exact McNemar."""
    ra = {r["seed"]: r for r in map(json.loads, open(a / "results.jsonl"))}
    rb = {r["seed"]: r for r in map(json.loads, open(b / "results.jsonl"))}
    common = sorted(set(ra) & set(rb))
    if not common:
        raise SystemExit("no scenes in common -- different splits?")
    only_a = sum(ra[s]["success"] and not rb[s]["success"] for s in common)
    only_b = sum(rb[s]["success"] and not ra[s]["success"] for s in common)
    both = sum(ra[s]["success"] and rb[s]["success"] for s in common)
    n_d = only_a + only_b
    ## two-sided exact binomial test on the discordant pairs
    p = min(1.0, 2 * sum(math.comb(n_d, i) for i in range(0, min(only_a, only_b) + 1)) / 2 ** n_d) if n_d else 1.0
    print(f"{len(common)} paired scenes")
    print(f"  A {a}: {sum(ra[s]['success'] for s in common)} successes")
    print(f"  B {b}: {sum(rb[s]['success'] for s in common)} successes")
    print(f"  both {both}, only A {only_a}, only B {only_b}  ->  McNemar exact p = {p:.4f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path)
    ap.add_argument("--dataset", type=Path, default=None, help="default: from train_config.json")
    ap.add_argument("--split", default="val", choices=list(TR.SPLITS))
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--n-action-steps", type=int, default=None)
    ap.add_argument("--max-seconds", type=float, default=45.0)
    ap.add_argument("--videos", type=int, default=0, help="save mp4s of the first N episodes")
    ap.add_argument("--workers", type=int, default=1, help="processes, each with its own copy of the policy")
    ap.add_argument("--gpus", type=int, nargs="*", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--compare", type=Path, nargs=2, default=None, metavar=("EVAL_A", "EVAL_B"))
    args = ap.parse_args()
    if args.compare:
        return compare(*args.compare)
    if args.checkpoint is None:
        raise SystemExit("--checkpoint is required")

    ckpt = args.checkpoint.resolve()
    setup = resolve_setup(ckpt, args.dataset)
    seeds = [TR.SPLITS[args.split] + i for i in range(args.episodes)]
    clash = setup["train_seeds"] & set(seeds)
    if clash:
        raise SystemExit(f"{len(clash)} eval scenes are in the training data (e.g. {sorted(clash)[:3]})")
    tag = f"sim_eval_{args.split}_{args.episodes}" + (f"_n{args.n_action_steps}" if args.n_action_steps else "")
    out = Path(args.out or ckpt.parent / tag)
    out.mkdir(parents=True, exist_ok=True)
    (out / "videos").mkdir(exist_ok=True)
    print(f"[eval] {setup['policy_type']} {ckpt}\n       dataset {setup['dataset']}\n"
          f"       dr={setup['pool_cfg']['dr']} clearance={setup['pool_cfg']['task_params']['clearance']} "
          f"cameras={setup['cameras']} size={setup['image_size']}  split={args.split} x{args.episodes}")

    jobs = list(enumerate(seeds))
    results = [None] * len(jobs)
    t0 = time.time()
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    n_w = max(1, min(args.workers, len(jobs)))
    procs = [ctx.Process(target=_worker, args=(i, jobs[i::n_w], ckpt, setup, args, out, q)) for i in range(n_w)]
    for p in procs:
        p.start()
    exited, n_done, errors = set(), 0, []
    with open(out / "results.jsonl", "w") as f:
        while len(exited) < n_w:
            m = get_or_dead(q, procs, exited, "eval")
            if m is None:
                errors.append("a worker died without reporting")
                continue
            kind, j, payload = m
            if kind == "exit":
                exited.add(j)
            elif kind == "error":
                errors.append(payload)
                print(f"[eval] worker {j} FAILED:\n{payload}", flush=True)
            else:
                results[j] = payload
                f.write(json.dumps(payload) + "\n")
                f.flush()
                n_done += 1
                ok = sum(r["success"] for r in results if r)
                print(f"[eval] {n_done}/{len(jobs)} seed {payload['seed']} {payload['end']:12s} "
                      f"stage={payload['stage']:9s} ({ok}/{n_done} ok, {(time.time() - t0) / 60:.1f} min)",
                      flush=True)
    for p in procs:
        p.join()
    if errors:
        raise SystemExit("[eval] a worker failed; results.jsonl holds what finished")
    s = summarize(results)
    s.update(checkpoint=str(ckpt), dataset=setup["dataset"], split=args.split,
             n_action_steps=args.n_action_steps, created=time.strftime("%Y-%m-%d %H:%M:%S"))
    (out / "summary.json").write_text(json.dumps(s, indent=1))
    print(f"[eval] {s['successes']}/{s['episodes']} = {100 * s['success_rate']:.1f} % "
          f"(95 % CI {100 * s['wilson95'][0]:.1f}-{100 * s['wilson95'][1]:.1f})")
    print(f"[eval] funnel {s['funnel']}   end {s['end']}")
    print(f"[eval] -> {out}")


if __name__ == "__main__":
    main()
