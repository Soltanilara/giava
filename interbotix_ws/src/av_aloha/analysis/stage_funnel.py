"""Per-stage reach and conditional success for every checkpoint that was scored.

    python stage_funnel.py
    python stage_funnel.py --scene shape_sorter --min-n 5
    python stage_funnel.py --since 2026-10-01 --include-assisted

Reads data_collection/rollouts/rollout_scores.jsonl (written by
rollout_policy.py --score) and prints, per (scene, checkpoint):

    stage   reached/n   p_j = reached_j / reached_(j-1)

p_j is the conditional success of stage j given that stage j-1 was reached,
and reached_j / n is q_(j+1), the chance of ever seeing stage j+1.  These are
the quantities in the Recovery-Coverage slides: a stage with small q gets
little experience from on-policy rollouts no matter how much we collect.

ASSISTED ROLLOUTS.  A record with `corrected` or `interventions` had help, so
its later stages are not the policy's.  By default they are dropped
(autonomous metrics).  --include-assisted keeps them, which gives the
"assisted stage reach" metric instead.  Never mix the two in one table.

Stage scores are by hand and occasionally inconsistent (a later stage marked
reached when an earlier one was not).  Those rows are counted and reported,
not repaired: p_j above 1.0 in the table is that, not a bug here.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from collections import defaultdict
from pathlib import Path

from ab_report import wilson


def checkpoint_name(path):
    """outputs/train/<job>/checkpoints/<step>/pretrained_model -> <job>@<step>"""
    parts = Path(path).parts
    if "checkpoints" in parts:
        i = parts.index("checkpoints")
        return f"{parts[i - 1]}@{parts[i + 1]}"
    return Path(path).name


def assisted(r):
    return bool(r.get("corrected") or r.get("interventions"))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scores", default=None)
    ap.add_argument("--scene", default=None, help="flower | shape_sorter")
    ap.add_argument("--since", default=None, help="YYYY-MM-DD")
    ap.add_argument("--min-n", type=int, default=10,
                    help="skip checkpoints with fewer rollouts than this")
    ap.add_argument("--include-assisted", action="store_true")
    args = ap.parse_args()

    here = Path(__file__).resolve().parent
    path = Path(args.scores or
                here.parent / "data_collection" / "rollouts" / "rollout_scores.jsonl")
    cutoff = (dt.datetime.strptime(args.since, "%Y-%m-%d").timestamp()
              if args.since else None)

    groups = defaultdict(list)
    n_assisted = 0
    for line in path.open():
        if not line.strip():
            continue
        r = json.loads(line)
        if not r.get("stages"):
            continue
        if args.scene and r.get("scene") != args.scene:
            continue
        if cutoff and r.get("wall_time", 0) < cutoff:
            continue
        if assisted(r):
            n_assisted += 1
            if not args.include_assisted:
                continue
        groups[(r["scene"], checkpoint_name(r["checkpoint"]))].append(r)

    kind = "assisted + autonomous" if args.include_assisted else "autonomous only"
    print(f"{path}\n{kind}; {n_assisted} assisted records "
          f"{'kept' if args.include_assisted else 'dropped'}\n")

    for (scene, ckpt), rs in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        n = len(rs)
        if n < args.min_n:
            continue
        stages = list(rs[0]["stages"])
        inconsistent = sum(
            1 for r in rs
            if any(r["stages"][b] and not r["stages"][a]
                   for a, b in zip(stages, stages[1:])))
        print(f"{scene}  {ckpt}   n={n}"
              + (f"   ({inconsistent} inconsistent)" if inconsistent else ""))
        prev = n
        for s in stages:
            k = sum(1 for r in rs if r["stages"].get(s))
            lo, hi = wilson(k, n)
            p = k / prev if prev else 0.0
            print(f"    {s:10} {k:3}/{n:<3} reach {k / n:4.2f} "
                  f"[{lo:.2f}, {hi:.2f}]   p_j {p:4.2f}")
            prev = k
        print()


if __name__ == "__main__":
    main()
