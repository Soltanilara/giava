"""Trajectory pools: what generate.py writes and render_dataset.py reads.

WHY PHYSICS AND PIXELS ARE SEPARATE STEPS
=========================================
Simulating an episode takes ~1 s.  Rendering three cameras for it and
encoding the video takes a minute, and the video is what fills the disk
(~13 KB per camera per frame at 640x480).  So generation stores only the
physics -- the full MuJoCo qpos at every tick plus everything the dataset
row needs -- and images are made afterwards from qpos.  That buys:
  * a 10k-episode pool in minutes, a few GB, on any machine
  * datasets at any resolution / camera set / label choice from the SAME
    episodes, without re-simulating (the 10/100/1k/10k sweep is four
    renders of one pool, so the smaller sets are nested in the bigger)
  * images that are exactly what a live rollout would have rendered: the
    model is rebuilt by reset(seed), and fingerprint() must match or the
    renderer refuses

A POOL
======
    <pool>/pool.json                  how it was generated (source, task
                                      params, domain-rand level, args, git)
    <pool>/episodes/s<seed>.npz       per-frame arrays (FRAME_KEYS)
    <pool>/episodes/s<seed>.json      per-episode record (success, events,
                                      interventions, fingerprint, ...)
    <pool>/episodes/s<seed>.labels.jsonl.gz   one dense label per frame

Episodes are named by SEED: generation is resumable (an existing .json
means done), parallel workers never collide, and "the first N episodes"
means the first N seeds, which is what makes subsets nested.  The .json is
written LAST, so a crash mid-episode leaves no record and the seed reruns.

SEED SPLITS
===========
Training pools use seeds below VAL_SEED_BASE.  eval_policy.py draws its
scenes from the val / test ranges, so a policy is never scored on a scene
it trained on.  generate.py refuses seeds outside the train range.
"""

from __future__ import annotations

import gzip
import json
import os
from pathlib import Path
from typing import Dict, Iterator, List, Optional

import numpy as np

VAL_SEED_BASE = 10_000_000
TEST_SEED_BASE = 20_000_000
SPLITS = {"val": VAL_SEED_BASE, "test": TEST_SEED_BASE}

## Row k = (state observed at tick k, command for tick k), as in the real
## recorder.  dtype matters: qpos stays float64 so re-rendering is exact.
FRAME_KEYS = {
    "qpos": np.float64,            # full MuJoCo state at the observation
    "state": np.float32,           # observation.state   (7,)
    "velocity": np.float32,        # observation.velocity
    "effort": np.float32,          # observation.effort
    "action": np.float32,          # the LABEL: what the controller wanted
    "action_executed": np.float32, # what was sent (differs under perturbation)
    "ee_pose": np.float32,         # observation.ee_pose.right (qw qx qy qz x y z)
    "env_state": np.float32,       # observation.environment_state (11,)
    "time": np.float64,            # sim seconds since reset
    "controller": np.int8,         # CONTROLLERS index
    "perturbed": np.bool_,         # a perturbation was active this tick
}
CONTROLLERS = ("expert", "policy")


def episode_stem(seed: int) -> str:
    return f"s{int(seed):08d}"


def _atomic_write_bytes(path: Path, data: bytes):
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def save_episode(pool: Path, seed: int, frames: Dict[str, np.ndarray], labels: List[Dict], record: Dict):
    ep_dir = Path(pool) / "episodes"
    ep_dir.mkdir(parents=True, exist_ok=True)
    stem = episode_stem(seed)
    n = len(frames["state"])
    missing = set(FRAME_KEYS) - set(frames)
    if missing:
        raise ValueError(f"episode {seed}: missing frame arrays {sorted(missing)}")
    for k, v in frames.items():
        if len(v) != n:
            raise ValueError(f"episode {seed}: {k} has {len(v)} rows, state has {n}")
    if len(labels) != n:
        raise ValueError(f"episode {seed}: {len(labels)} labels for {n} frames")
    import io
    buf = io.BytesIO()
    np.savez_compressed(buf, **{k: np.asarray(frames[k], FRAME_KEYS[k]) for k in FRAME_KEYS})
    _atomic_write_bytes(ep_dir / f"{stem}.npz", buf.getvalue())
    lab = "".join(json.dumps(l, default=_jsonable) + "\n" for l in labels).encode()
    _atomic_write_bytes(ep_dir / f"{stem}.labels.jsonl.gz", gzip.compress(lab, 6))
    record = dict(record, seed=int(seed), n_frames=n)
    _atomic_write_bytes(ep_dir / f"{stem}.json", json.dumps(record, default=_jsonable).encode())
    return record


def load_frames(pool: Path, seed: int) -> Dict[str, np.ndarray]:
    with np.load(Path(pool) / "episodes" / f"{episode_stem(seed)}.npz") as z:
        return {k: z[k] for k in z.files}


def load_labels(pool: Path, seed: int) -> List[Dict]:
    with gzip.open(Path(pool) / "episodes" / f"{episode_stem(seed)}.labels.jsonl.gz", "rt") as f:
        return [json.loads(l) for l in f if l.strip()]


def load_record(pool: Path, seed: int) -> Optional[Dict]:
    p = Path(pool) / "episodes" / f"{episode_stem(seed)}.json"
    return json.loads(p.read_text()) if p.exists() else None


def iter_records(pool: Path) -> Iterator[Dict]:
    """Every finished episode, in seed order."""
    ep_dir = Path(pool) / "episodes"
    if not ep_dir.is_dir():
        return
    for p in sorted(ep_dir.glob("s*.json")):
        yield json.loads(p.read_text())


def read_pool_config(pool: Path) -> Dict:
    p = Path(pool) / "pool.json"
    if not p.exists():
        raise SystemExit(f"{pool} is not a trajectory pool (no pool.json)")
    return json.loads(p.read_text())


def write_or_check_pool_config(pool: Path, cfg: Dict, compare_keys) -> Dict:
    """First run writes pool.json.  Later runs must agree on everything that
    changes what an episode IS, so one pool never mixes two generators."""
    pool = Path(pool)
    p = pool / "pool.json"
    if p.exists():
        old = json.loads(p.read_text())
        diff = {k: (old.get(k), cfg.get(k)) for k in compare_keys
                if json.dumps(old.get(k), sort_keys=True, default=_jsonable)
                != json.dumps(cfg.get(k), sort_keys=True, default=_jsonable)}
        if diff:
            lines = "\n".join(f"  {k}: pool has {a!r}, this run {b!r}" for k, (a, b) in diff.items())
            raise SystemExit(f"{pool} was generated with different settings:\n{lines}\n"
                             f"Use a new --out, or the same settings to extend it.")
        return old
    pool.mkdir(parents=True, exist_ok=True)
    _atomic_write_bytes(p, json.dumps(cfg, indent=1, default=_jsonable).encode())
    return cfg


def _jsonable(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, Path):
        return str(x)
    return str(x)


def code_fingerprint() -> str:
    """Hash of everything that decides what an episode IS: the sim's Python
    (scene, actuator, cameras, domain rand, task, expert, play, perturber,
    supervisor, labels, generator), its params/*.json (fitted actuator,
    cameras, scene) and the real texture images domain_rand draws from.

    pool.json stores it and generate.py refuses to extend a pool when it has
    changed: on 2026-11-02 a pool was resumed across an expert fix and ended
    up holding two experts' episodes, with nothing to tell them apart."""
    import hashlib
    import _giava_paths
    here = Path(__file__).resolve().parent
    files = sorted(list(here.glob("*.py")) + list((here / "tasks").glob("*.py"))
                   + list((here / "params").glob("*.json")) + list((here / "textures" / "real").rglob("*.png")))
    ## from outside sim/: the robot model, and the named reset pose
    files += [_giava_paths.REPO_ROOT / "giava.urdf", _giava_paths.SCRIPTS_DIR / "arm_config.py"]
    skip = ("selftest", "fit_", "compare_", "eval_", "render_", "annotate_", "textures_from_real",
            "collect_sim", "procs")
    h = hashlib.sha1()
    for f in files:
        if f.name.startswith(skip) or (f.suffix == ".json" and ".bak" in f.name):
            continue                      # tools that cannot change an episode
        h.update(f.name.encode())
        h.update(f.read_bytes())
    return h.hexdigest()[:12]


def git_describe() -> str:
    import subprocess
    try:
        here = Path(__file__).resolve().parent
        rev = subprocess.run(["git", "-C", str(here), "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=5).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(here), "status", "--porcelain", "--", "."],
                               capture_output=True, text=True, timeout=5).stdout.strip()
        return rev + ("+dirty" if dirty else "")
    except Exception:
        return "unknown"
