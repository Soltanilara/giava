"""Write sim ground truth into LeRobot's language columns.

    python sim/annotate_gt.py <dataset_root> --dry-run              # build + validate rows, write nothing
    python sim/annotate_gt.py <dataset_root> --out <copy_root>      # annotated COPY

lerobot 0.6 has a VLM annotation pipeline (`lerobot-annotate`,
lerobot/annotations/steerable_pipeline) that writes `language_persistent`
(plan / subtask / memory) and `language_events` columns into the dataset
parquet.  This writes the SAME columns from ground truth, through the same
validator and writer, so a sim dataset carries:

  plan      at t=0: the steps of the episode in words (the task's steps,
            or for play the primitives in order)
  subtask   at every phase change: what the arm is doing now
            ("lift the peg", "line the peg up with the hole", ...)

Why: (1) language conditioning for the policy straight from the data, in
the format lerobot's language-aware policies already read; (2) the yardstick
for a VLM labeller -- run lerobot-annotate on a COPY of the same dataset and
compare its subtask spans to these before trusting it on real episodes.

The per-frame dense labels (relations in cm, contacts, error, hint) stay in
meta/sim_labels.jsonl.gz: broadcasting them through a persistent column
would copy every episode's rows into every one of its frames.

It writes a COPY, never the dataset it reads.  Reading the language columns
back needs HF `datasets` >= 4 (`datasets.List`); every conda env on lara98
has 3.3.2 (checked 2026-11-02), and a dataset with the columns cannot be
opened there AT ALL -- not even for training that ignores them.  So the
training datasets stay unannotated, the annotated copy is for an env with
newer `datasets` (or lerobot-annotate comparisons), and this script refuses
to write unless the running env can read the result.
"""

from __future__ import annotations

## torch BEFORE numpy: see sysid/trials.py
import torch  # noqa: F401

import argparse
import gzip
import json
import shutil
from collections import defaultdict
from pathlib import Path

import _giava_paths  # noqa: F401

## what each expert / play phase is, as an operator would say it
PHASE_TEXT = {
    "approach": "move above the peg",
    "regrasp": "go back to the peg to grasp it again",
    "clear": "move up and out of the way",
    "descend": "lower the gripper around the peg",
    "grasp": "close the gripper on the peg",
    "lift": "lift the peg",
    "transport": "carry the peg over the hole",
    "carry": "carry the peg",
    "align": "line the peg up with the hole",
    "insert": "push the peg into the hole",
    "retry": "lift the peg a little and re-centre it over the hole",
    "release": "open the gripper",
    "retreat": "move the gripper away",
    "reach": "move the gripper over the table",
    "lower": "lower the peg onto the table",
    "done": "hold still",
}
## while a policy drives there is no intent to read, only progress
STAGE_TEXT = {
    "none": "reach for the peg",
    "grasped": "lift the peg",
    "lifted": "carry the peg over the hole",
    "over_hole": "insert the peg",
    "entered": "push the peg into the hole",
    "success": "let go of the peg",
}
TASK_PLAN = ("1. pick up the red peg  2. carry it over the hole in the blue block  "
             "3. line it up and push it in  4. let go")


def subtask_text(lab) -> str:
    ph = lab.get("phase", "unknown")
    if ph == "policy":
        return STAGE_TEXT.get(lab.get("stage", "none"), "reach for the peg")
    if lab.get("instruction") and ph in ("reach", "carry", "approach"):
        return lab["instruction"]
    return PHASE_TEXT.get(ph, ph)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("root", type=Path)
    ap.add_argument("--out", type=Path, default=None, help="where to write the annotated copy")
    ap.add_argument("--dry-run", action="store_true", help="build and validate the rows only")
    args = ap.parse_args()
    if not args.dry_run and args.out is None:
        raise SystemExit("give --out <copy_root> (this never annotates in place) or --dry-run")
    import datasets as hf_datasets
    if not args.dry_run and not hasattr(hf_datasets, "List"):
        raise SystemExit(f"HF datasets {hf_datasets.__version__} cannot read lerobot's language columns "
                         f"(needs datasets.List, >= 4.0).  The copy would be unreadable here; run in an "
                         f"env with newer datasets, or use --dry-run to check the rows.")
    src = args.root.resolve()
    if args.dry_run:
        root = src
    else:
        root = args.out.resolve()
        if root.exists():
            raise SystemExit(f"{root} exists")
        shutil.copytree(src, root)
        print(f"[annotate_gt] copied {src} -> {root}")

    import lerobot.policies.factory  # noqa: F401  (import-order guard)
    from lerobot.annotations.steerable_pipeline.executor import Executor
    from lerobot.annotations.steerable_pipeline.reader import iter_episodes
    from lerobot.annotations.steerable_pipeline.staging import EpisodeStaging
    from lerobot.annotations.steerable_pipeline.validator import StagingValidator
    from lerobot.annotations.steerable_pipeline.writer import LanguageColumnsWriter

    labels = defaultdict(list)
    with gzip.open(root / "meta" / "sim_labels.jsonl.gz", "rt") as f:
        for line in f:
            r = json.loads(line)
            labels[r["episode_index"]].append(r)
    eps = {}
    with open(root / "meta" / "sim_episodes.jsonl") as f:
        for line in f:
            r = json.loads(line)
            eps[r["episode_index"]] = r

    records = list(iter_episodes(root))
    if len(records) != len(eps):
        raise SystemExit(f"{len(records)} episodes in the parquet, {len(eps)} in sim_episodes.jsonl")
    import tempfile
    staging_dir = Path(tempfile.mkdtemp(prefix="annotate_gt_"))
    shutil.rmtree(staging_dir, ignore_errors=True)
    n_rows = 0
    for rec in records:
        ep = rec.episode_index
        labs = sorted(labels[ep], key=lambda r: r["frame_index"])
        ts = rec.frame_timestamps
        if len(labs) != len(ts):
            raise SystemExit(f"episode {ep}: {len(labs)} labels for {len(ts)} frames")
        hist = eps[ep].get("play_history")
        plan = ("  ".join(f"{i + 1}. {h['text']}" for i, h in enumerate(hist)) if hist else TASK_PLAN)
        rows = [{"role": "assistant", "content": plan, "style": "plan", "timestamp": float(ts[0])}]
        prev = None
        for k, lab in enumerate(labs):
            text = subtask_text(lab)
            if text != prev:
                rows.append({"role": "assistant", "content": text, "style": "subtask", "timestamp": float(ts[k])})
                prev = text
        EpisodeStaging(staging_dir, ep).write("plan", rows)
        n_rows += len(rows)

    report = StagingValidator().validate(records, staging_dir)
    print(f"[annotate_gt] validator: {report.summary()}")
    if not report.ok:
        raise SystemExit("[annotate_gt] validation failed; nothing written")
    if args.dry_run:
        first = EpisodeStaging(staging_dir, records[0].episode_index).read("plan")
        for r in first[:12]:
            print(f"   t={r['timestamp']:6.2f}  {r['style']:8s} {r['content']}")
        shutil.rmtree(staging_dir)
        print(f"[annotate_gt] dry run: {n_rows} rows over {len(records)} episodes would be written")
        return
    written = LanguageColumnsWriter().write_all(records, staging_dir, root)
    Executor._ensure_annotation_metadata_in_info(root)
    shutil.rmtree(staging_dir)
    print(f"[annotate_gt] {n_rows} rows over {len(records)} episodes -> {len(written)} parquet file(s)")

    ## read one frame back the way training will
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    ds = LeRobotDataset(f"deviamar/{root.name}", root=str(root))
    item = ds[0]
    lp = item.get("language_persistent")
    print(f"[annotate_gt] frame 0 carries {len(lp) if lp is not None else 0} persistent rows; "
          f"first subtask: {next((r['content'] for r in (lp or []) if r['style'] == 'subtask'), None)!r}")


if __name__ == "__main__":
    main()
