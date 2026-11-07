"""One command: generate a pool and render it into a dataset.

    python sim/collect_sim.py --episodes 50                       # clean expert, dr light
    python sim/collect_sim.py --episodes 200 --source perturbed --name peg_dart
    python sim/collect_sim.py --episodes 5 --cameras top_scene right_wrist --dr none   # quick look

A convenience for small runs.  It is exactly
    generate.py --source S --n N --out <run>_pool
    render_dataset.py --take <run>_pool:N --out <run>
so it inherits their guarantees (the real recorder's schema, meta.json,
episode_outcomes.jsonl, dense labels, verification).  For the scaling study
use the two steps directly: one big pool, several renders of it.

Until 2026-11-02 this script simulated and wrote the dataset in one pass.
That version wrote no meta.json (train_real.py could not open its output),
put episode_outcomes.jsonl under meta/ where --successes-only never looked,
and printed "verified" whatever the verifier said.

Written to data_collection/dataset/lerobot/sim_<name>/<stamp>/ next to the
real datasets (override with --root); the pool sits beside it as
<stamp>_pool/.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import _giava_paths

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--name", default="peg_insertion")
    ap.add_argument("--source", default="expert", choices=["expert", "perturbed", "play"])
    ap.add_argument("--cameras", nargs="+", default=["top_scene", "low_scene", "right_wrist"])
    ap.add_argument("--size", default="240x320")
    ap.add_argument("--dr", default="light", choices=["none", "light", "full"])
    ap.add_argument("--clearance", type=float, default=0.002)
    ap.add_argument("--style", default="clean", choices=["random", "clean"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--success-only", action="store_true",
                    help="render only successful episodes (default: all, failures marked)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--root", type=Path, default=None)
    args = ap.parse_args()

    run = args.root or (_giava_paths.SCRIPTS_DIR / "dataset" / "lerobot" / f"sim_{args.name}"
                        / time.strftime("%Y%m%d_%H%M%S"))
    pool = run.parent / f"{run.name}_pool"
    py = sys.executable
    subprocess.run([py, str(HERE / "generate.py"), "--source", args.source, "--n", str(args.episodes),
                    "--out", str(pool), "--seed-start", str(args.seed), "--dr", args.dr,
                    "--style", args.style, "--clearance", str(args.clearance),
                    "--workers", str(args.workers)], check=True)
    ## explicit filter: an expert pool's default would be success-only
    flt = "success" if args.success_only else "all"
    take = f"{pool}:{_count(pool, flt)}:{flt}"
    subprocess.run([py, str(HERE / "render_dataset.py"), "--take", take, "--out", str(run),
                    "--cameras", *args.cameras, "--size", args.size, "--workers", str(args.workers)],
                   check=True)


def _count(pool: Path, flt: str) -> int:
    import trajectory as TR
    return sum(1 for r in TR.iter_records(pool) if flt == "all" or r["success"])


if __name__ == "__main__":
    main()
