"""Render trajectory pools into a LeRobot dataset the real training code reads.

    # the 10/100/1k/10k sweep: four renders of one pool, nested by seed
    python sim/render_dataset.py --take <pool>:100 --out <root>/sim_peg_expert_100

    # base demos + correction data, in that order
    python sim/render_dataset.py --take <expert_pool>:1000 --take <perturbed_pool>:250 \
        --out <root>/sim_peg_expert1000_dart250

    # play data with the per-segment instruction as the LeRobot task string
    python sim/render_dataset.py --take <play_pool>:500 --task-text instruction --out ...

--take POOL[:N[:FILTER]]
    the first N episodes of POOL in seed order that pass FILTER
    (success | all | failure).  FILTER defaults to `success` for expert and
    perturbed pools and `all` for play and policy pools.  Asking for more
    than the pool has is an ERROR, never a silently smaller dataset.

WHAT COMES OUT (same layout as a real data_collection.py run)
    LeRobot v3 dataset   features from data_collection/dataset.py
                         build_dataset_features("right", cameras) -- the
                         real recorder's schema -- with the images at
                         --size, plus observation.environment_state
    meta.json            task / mode / joint names / cameras / fps, what
                         train_real.py checks, plus a `sim` block
    episode_outcomes.jsonl   success / failure per episode (train_real.py
                         --successes-only reads it)
    meta/sim_episodes.jsonl  per episode: pool, seed, source, events,
                         interventions, perturbations, play history
    meta/sim_labels.jsonl.gz one dense label per frame (tasks/labels.py +
                         controller / perturbed / stage / instruction)
    sim_config.json      everything needed to rebuild the sim for an
                         evaluation that matches this dataset

POLICY POOLS (generate.py --source policy) hold rollouts where a policy drove
and the oracle expert took over.  The policy's own frames are labelled
with the policy's own actions -- training on them would teach it its own
mistakes.  So by default (--policy-frames expert-segments) each stretch the
EXPERT controlled becomes its own dataset episode, from the takeover to the
hand-back or the end (HG-DAgger).  --policy-frames keep renders whole
episodes, takeovers and all (closer to RaC's complete trajectories);
meta/sim_labels.jsonl.gz marks every frame's controller either way.

`action` is the controller's INTENDED command (the label).  It equals what
was sent except during perturbations; --action executed stores what was
sent instead.

IMAGES are rendered from the stored qpos after reset(seed) rebuilt the
episode's model; the model fingerprint has to match the one recorded at
generation or this stops.  Rendering is parallel (--workers shards, then
lerobot's aggregate_datasets), resumable (a finished shard is kept), and
preceded by a disk-space estimate from a one-episode probe.
"""

from __future__ import annotations

## torch BEFORE numpy: see sysid/trials.py
import torch  # noqa: F401

import argparse
import gzip
import json
import multiprocessing as mp
import os
import shutil
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")

import _giava_paths  # noqa: F401
import trajectory as TR
from procs import get_or_dead

DEFAULT_FILTER = {"expert": "success", "perturbed": "success", "play": "all", "policy": "all"}


# ---------------------------------------------------------------------- #
def parse_take(spec: str):
    """POOL, POOL:N or POOL:N:FILTER -> (path, N or None, FILTER or None)."""
    parts = spec.split(":")
    if len(parts) >= 3 and parts[-2].isdigit() and parts[-1] in ("success", "all", "failure"):
        return Path(":".join(parts[:-2])), int(parts[-2]), parts[-1]
    if len(parts) >= 2 and parts[-1].isdigit():
        return Path(":".join(parts[:-1])), int(parts[-1]), None
    return Path(spec), None, None


def _segments(pool: Path, rec: Dict, mode: str, min_len: int = 25):
    """[(start, end)) frame ranges to render for one episode."""
    if rec["source"] != "policy" or mode == "keep":
        return [(0, rec["n_frames"])]
    ctl = TR.load_frames(pool, rec["seed"])["controller"]
    expert = (ctl == TR.CONTROLLERS.index("expert")).astype(np.int8)
    edges = np.flatnonzero(np.diff(np.r_[0, expert, 0]))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2]) if b - a >= min_len]


def select(takes: List[str], policy_frames: str = "expert-segments") -> List[Dict]:
    out = []
    for spec in takes:
        pool, n, flt = parse_take(spec)
        cfg = TR.read_pool_config(pool)
        flt = flt or DEFAULT_FILTER[cfg["source"]]
        if flt not in ("success", "all", "failure"):
            raise SystemExit(f"--take {spec}: filter must be success|all|failure")
        recs = [r for r in TR.iter_records(pool)
                if flt == "all" or (r["success"] if flt == "success" else not r["success"])]
        if n is not None:
            if len(recs) < n:
                raise SystemExit(f"--take {spec}: asked for {n} {flt} episodes, {pool} has {len(recs)}. "
                                 f"Generate more (same command, larger --n) rather than train on fewer.")
            recs = recs[:n]
        ## seed order is what makes the subsets nested; make sure of it
        seeds = [r["seed"] for r in recs]
        assert seeds == sorted(seeds), "pool records not in seed order"
        print(f"[render] {pool}: {len(recs)} {flt} episodes ({cfg['source']}, dr={cfg['dr']}), "
              f"seeds {seeds[0] if seeds else '-'}..{seeds[-1] if seeds else '-'}")
        for r in recs:
            for a, b in _segments(pool, r, policy_frames):
                out.append({"pool": str(pool.resolve()), "cfg": cfg, "rec": r, "span": (a, b)})
        if cfg["source"] == "policy":
            print(f"[render]   policy pool, --policy-frames {policy_frames}: "
                  f"{sum(1 for o in out if o['pool'] == str(pool.resolve()))} episode(s) to render")
    if not out:
        raise SystemExit("nothing selected")
    return out


def build_features(cameras, size, env_names):
    import dataset as D        # data_collection/dataset.py -- the real recorder's schema
    f = D.build_dataset_features("right", list(cameras))
    for c in cameras:
        f[f"observation.images.{c}"]["shape"] = (int(size[0]), int(size[1]), 3)
    f["observation.environment_state"] = {"dtype": "float32", "shape": (len(env_names),), "names": env_names}
    return f


# ---------------------------------------------------------------------- #
class Renderer:
    """One sim per pool config; reset(seed) rebuilds an episode's model."""

    def __init__(self, cameras, size):
        self.cameras, self.size = list(cameras), tuple(size)
        self.sims = {}

    def sim_for(self, cfg):
        key = json.dumps({k: cfg[k] for k in ("task_params", "dr", "control_hz", "camera_set")}, sort_keys=True)
        if key not in self.sims:
            from generate import build_sim
            sim, task = build_sim(cfg, render=True, image_size=self.size)
            missing = [c for c in self.cameras if c not in sim.camera_names]
            if missing:
                raise SystemExit(f"cameras {missing} not in the sim ({sim.camera_names})")
            self.sims[key] = (sim, task)
        return self.sims[key]

    def episode_frames(self, item, task_text: str, action_key: str):
        cfg, rec = item["cfg"], item["rec"]
        pool, seed = Path(item["pool"]), rec["seed"]
        sim, task = self.sim_for(cfg)
        sim.reset(seed=seed)
        fp = sim.fingerprint()
        if fp != rec["fingerprint"]:
            raise SystemExit(
                f"{pool} seed {seed}: the rebuilt scene differs from the one generated "
                f"(fingerprint {fp} != {rec['fingerprint']}).  Something that reset(seed) "
                f"depends on changed since generation -- task params, domain_rand.py, the "
                f"scene builder, the texture folders.  Regenerate the pool.")
        F = TR.load_frames(pool, seed)
        labels = TR.load_labels(pool, seed)
        n = len(F["state"])
        if n != rec["n_frames"] or len(labels) != n:
            raise SystemExit(f"{pool} seed {seed}: {n} frames, {len(labels)} labels, record says {rec['n_frames']}")
        a, b = item["span"]
        for k in range(a, b):
            ## the ORIGINAL tick, so a segment's pixels (noise included) are
            ## the ones the policy saw live
            imgs = sim.render_state(F["qpos"][k], k, self.cameras)
            t = np.array([F["time"][k]], np.float64)
            frame = {
                "observation.state": F["state"][k],
                "observation.velocity": F["velocity"][k],
                "observation.effort": F["effort"][k],
                "action": F[action_key][k],
                "observation.ee_pose.right": F["ee_pose"][k],
                "observation.timestamps.right": t,
                "observation.environment_state": F["env_state"][k],
            }
            for c in self.cameras:
                frame[f"observation.images.{c}"] = imgs[c]
                frame[f"observation.timestamps.{c}"] = t
            text = task.instruction
            if task_text == "instruction" and labels[k].get("instruction"):
                text = labels[k]["instruction"]
            yield frame, text, labels[k]


def render_shard(shard_root: Path, items: List[Dict], args, repo_id: str) -> List[Dict]:
    """Render `items` into one LeRobot dataset at shard_root."""
    import lerobot.policies.factory  # noqa: F401  (import-order guard)
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    import dataset as D
    from tasks.peg_insertion import PegInsertion
    feats = build_features(args.cameras, args.size, PegInsertion.ENV_STATE_NAMES)
    if shard_root.exists():
        shutil.rmtree(shard_root)            # a half-written shard is never reused
    ds = LeRobotDataset.create(repo_id=repo_id, root=str(shard_root), fps=args.fps, features=feats,
                               streaming_encoding=True, encoder_queue_maxsize=120,
                               rgb_encoder=D._rgb_encoder_from_env())
    rend = Renderer(args.cameras, args.size)
    done = []
    t0 = time.time()
    for i, it in enumerate(items):
        n = 0
        for frame, text, _lab in rend.episode_frames(it, args.task_text, args.action_key):
            ds.add_frame(frame, task=text)
            n += 1
        ds.save_episode()
        done.append({"pool": it["pool"], "seed": it["rec"]["seed"], "span": list(it["span"]), "n_frames": n})
        if args.verbose or i == 0 or (i + 1) % 25 == 0 or i + 1 == len(items):
            el = time.time() - t0
            print(f"[render] {shard_root.name}: {i + 1}/{len(items)} episodes, "
                  f"{el / (i + 1):.1f} s/ep, eta {el / (i + 1) * (len(items) - i - 1) / 60:.1f} min", flush=True)
    ds.finalize()
    for s in rend.sims.values():
        s[0].close()
    return done


def _shard_main(i, shard_root, items, args, repo_id, q):
    if args.gpus:
        os.environ["MUJOCO_EGL_DEVICE_ID"] = str(args.gpus[i % len(args.gpus)])
    try:
        done = render_shard(shard_root, items, args, repo_id)
        (shard_root.parent / f"{shard_root.name}.done.json").write_text(json.dumps(done))
        q.put((i, "ok", None))
    except BaseException:
        import traceback
        q.put((i, "error", traceback.format_exc()))


def _dir_bytes(p: Path) -> int:
    return sum(f.stat().st_size for f in Path(p).rglob("*") if f.is_file())


def estimate_disk(items, args, work: Path, repo_id: str):
    """Render the first episode alone, scale its size to the whole selection."""
    probe = work / "probe"
    render_shard(probe, items[:1], args, repo_id)
    per_frame = _dir_bytes(probe) / max(1, items[0]["span"][1] - items[0]["span"][0])
    shutil.rmtree(probe)
    total_frames = sum(it["span"][1] - it["span"][0] for it in items)
    need = per_frame * total_frames
    ## sharded output exists twice for a moment: shards, then the aggregate
    need_peak = need * (2.0 if args.workers > 1 else 1.0) * 1.15
    free = shutil.disk_usage(work).free
    print(f"[render] estimate: {per_frame / 1024:.1f} KB/frame x {total_frames} frames = {need / 1e9:.2f} GB "
          f"(peak {need_peak / 1e9:.2f} GB); free on {work}: {free / 1e9:.1f} GB")
    if need_peak > free:
        raise SystemExit(f"not enough disk: needs ~{need_peak / 1e9:.1f} GB, {free / 1e9:.1f} GB free.  "
                         f"Render to a bigger disk (--out), use fewer cameras or a smaller --size.")


# ---------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--take", action="append", required=True, metavar="POOL[:N[:FILTER]]")
    ap.add_argument("--out", type=Path, required=True, help="dataset root to create (must not exist)")
    ap.add_argument("--cameras", nargs="+", default=["top_scene", "low_scene", "right_wrist"])
    ap.add_argument("--size", default="240x320", help="HxW of the stored images (native 480x640)")
    ap.add_argument("--task-text", default="task", choices=["task", "instruction"],
                    help="LeRobot task string: the task instruction, or each frame's play/segment "
                         "instruction where there is one")
    ap.add_argument("--action", default="label", choices=["label", "executed"],
                    help="`action` column: what the controller wanted (DART label) or what was sent")
    ap.add_argument("--policy-frames", default="expert-segments", choices=["expert-segments", "keep"],
                    help="policy pools: render only the expert's takeover segments (HG-DAgger) or whole episodes")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--gpus", type=int, nargs="*", default=None)
    ap.add_argument("--skip-disk-check", action="store_true")
    ap.add_argument("--keep-shards", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    args.size = tuple(int(x) for x in args.size.lower().split("x"))
    args.action_key = "action" if args.action == "label" else "action_executed"
    out = args.out.resolve()
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} exists and is not empty; pick a new --out")

    items = select(args.take, args.policy_frames)
    hz = {it["cfg"]["control_hz"] for it in items}
    if len(hz) != 1:
        raise SystemExit(f"pools at different control rates {hz} cannot share a dataset")
    args.fps = int(round(hz.pop()))
    name = out.name
    repo_id = f"deviamar/{name}"
    work = out.parent / f".{name}.shards"
    work.mkdir(parents=True, exist_ok=True)
    out.parent.mkdir(parents=True, exist_ok=True)

    if not args.skip_disk_check:
        estimate_disk(items, args, work, repo_id)

    ## contiguous blocks, so shard order = selection order
    n_sh = max(1, min(args.workers, len(items)))
    bounds = np.linspace(0, len(items), n_sh + 1).round().astype(int)
    blocks = [items[bounds[i]:bounds[i + 1]] for i in range(n_sh)]
    shard_roots = [work / f"shard_{i:03d}" for i in range(n_sh)]

    todo = []
    for i, (root, blk) in enumerate(zip(shard_roots, blocks)):
        marker = work / f"{root.name}.done.json"
        want = [{"pool": it["pool"], "seed": it["rec"]["seed"], "span": list(it["span"])} for it in blk]
        if marker.exists() and [{k: d[k] for k in ("pool", "seed", "span")}
                                for d in json.loads(marker.read_text())] == want:
            print(f"[render] {root.name}: already rendered, keeping it")
            continue
        marker.unlink(missing_ok=True)
        todo.append(i)
    t0 = time.time()
    if todo:
        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        procs = {i: ctx.Process(target=_shard_main, args=(i, shard_roots[i], blocks[i], args, repo_id, q))
                 for i in todo}
        for p in procs.values():
            p.start()
        errors, exited = [], set()
        while len(exited) < len(procs):
            m = get_or_dead(q, procs, exited, "render")
            if m is None:                       # died without a word (killed / segfault)
                errors.append("?")
                continue
            i, kind, msg = m
            exited.add(i)
            if kind == "error":
                errors.append(i)
                print(f"[render] shard {i} FAILED:\n{msg}", flush=True)
        for p in procs.values():
            p.join()
        if errors:
            raise SystemExit(f"[render] shards {errors} failed; fix and re-run the same command "
                             f"(finished shards are kept)")
    print(f"[render] shards done in {(time.time() - t0) / 60:.1f} min")

    done = [d for r in shard_roots for d in json.loads((work / f"{r.name}.done.json").read_text())]
    if len(shard_roots) == 1:
        shutil.move(str(shard_roots[0]), str(out))
    else:
        from lerobot.datasets.aggregate import aggregate_datasets
        aggregate_datasets(repo_ids=[f"{repo_id}_{r.name}" for r in shard_roots], aggr_repo_id=repo_id,
                           roots=shard_roots, aggr_root=out)
    write_sidecars(out, items, done, args)
    verify(out, done)
    if not args.keep_shards:
        shutil.rmtree(work)
    print(f"[render] {len(done)} episodes, {sum(d['n_frames'] for d in done)} frames -> {out}")


def write_sidecars(out: Path, items, done, args):
    import dataset as D
    from tasks.peg_insertion import PegInsertion
    assert [(it["pool"], it["rec"]["seed"], list(it["span"])) for it in items] == \
        [(d["pool"], d["seed"], d["span"]) for d in done]
    task = PegInsertion()
    meta = {
        "task": out.name, "mode": "right", "active_arms": ["right"],
        "joint_names": D.build_state_names(["right"]), "active_cameras": list(args.cameras),
        "state_dim": 7, "action_dim": 7, "fps": args.fps,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "sim": {"image_size": list(args.size), "action": args.action, "task_text": args.task_text,
                "takes": args.take, "git": TR.git_describe(),
                ## datasets compared in one study must share these: GOP and
                ## codec change both the pixels and the file size
                "encoder": {k: os.environ.get(k) for k in ("GIAVA_VCODEC", "GIAVA_VIDEO_GOP")}},
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    pools = {}
    for it in items:
        pools.setdefault(it["pool"], it["cfg"])
    (out / "sim_config.json").write_text(json.dumps({
        "pools": pools, "cameras": list(args.cameras), "image_size": list(args.size), "fps": args.fps,
        "action": args.action, "task_text": args.task_text,
        ## eval_policy.py checks its scenes against these
        "train_seeds": {p: [it["rec"]["seed"] for it in items if it["pool"] == p] for p in pools},
    }, indent=1, default=TR._jsonable))
    with open(out / "episode_outcomes.jsonl", "w") as fo, open(out / "meta" / "sim_episodes.jsonl", "w") as fe, \
            gzip.open(out / "meta" / "sim_labels.jsonl.gz", "wt") as fl:
        for ep, (it, d) in enumerate(zip(items, done)):
            rec = it["rec"]
            fo.write(json.dumps({"episode_index": ep, "outcome": "success" if rec["success"] else "failure",
                                 "num_frames": d["n_frames"], "task": task.instruction,
                                 "wall_time": time.time()}) + "\n")
            a, b = it["span"]
            fe.write(json.dumps({"episode_index": ep, "pool": it["pool"], "span": [a, b], **rec},
                                default=TR._jsonable) + "\n")
            for k, lab in enumerate(TR.load_labels(Path(it["pool"]), rec["seed"])[a:b]):
                fl.write(json.dumps({"episode_index": ep, "frame_index": k, "source_tick": a + k, **lab}) + "\n")


def verify(out: Path, done):
    """The dataset must hold exactly the rendered episodes, in order."""
    import pyarrow.parquet as pq
    import dataset as D
    ok, lines = D.verify_finalized_dataset(out)
    for l in lines:
        print(f"[verify] {l}")
    if not ok:
        raise SystemExit(f"[render] {out} FAILED verification (above)")
    ep = pq.read_table(sorted((out / "meta" / "episodes").rglob("*.parquet"))).to_pydict()
    got = [int(x) for x in ep["length"]]
    want = [d["n_frames"] for d in done]
    if got != want:
        bad = [i for i, (a, b) in enumerate(zip(got, want)) if a != b][:5]
        raise SystemExit(f"[render] episode lengths differ from the trajectories (first at {bad}); "
                         f"{len(got)} episodes in the dataset, {len(want)} rendered")
    print(f"[render] verified: {len(got)} episodes, lengths match the trajectories one for one")


if __name__ == "__main__":
    main()
