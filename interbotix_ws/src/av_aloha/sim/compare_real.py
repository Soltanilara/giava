"""Put a sim render next to a real frame from the same joint state.

This is the check for everything visual: camera poses, table and frame
geometry, arm placement, lens model.  If the sim is right, the arm, the
frame bars and the table edges line up in the overlay.

    # a recorded dataset frame: the sim takes the right + middle arm joint
    # state from that frame, renders every camera, and overlays
    python sim/compare_real.py --dataset <run_dir> --index 300

    # any still image, with the arms at named poses
    python sim/compare_real.py --image top_scene=calibration/data/measurements/.../origin_top_scene.png

Writes, per camera, <out>/<cam>_compare.png: real | sim | 50/50 blend with
the sim's edges drawn in magenta over the real image.

Datasets recorded before 2026-09-11 carry the middle waist in the
pre-re-clock driver frame; that is detected from the run's timestamp
(--middle-reclock overrides).
"""

from __future__ import annotations

## torch BEFORE numpy: in gym_av312, `import numpy` then `import lerobot.policies.factory`
## segfaults (2026-10-15); torch first does not.  Keep this the first import.
import torch  # noqa: F401

import argparse
import os
import re
from pathlib import Path

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")

import _giava_paths  # noqa: F401

HERE = Path(__file__).resolve().parent


def overlay(real: np.ndarray, sim: np.ndarray) -> np.ndarray:
    import cv2
    blend = (0.5 * real.astype(np.float32) + 0.5 * sim.astype(np.float32)).astype(np.uint8)
    edges = cv2.Canny(cv2.cvtColor(sim, cv2.COLOR_RGB2GRAY), 40, 120)
    edged = real.copy()
    edged[edges > 0] = (255, 0, 255)
    return np.concatenate([real, sim, blend, edged], axis=1)


def reclock_for_run(run_dir: Path) -> float:
    m = re.search(r"(20\d{6})_\d{6}", str(run_dir))
    if m and m.group(1) < "20260911":
        return 0.0
    return -np.pi


def load_dataset_frame(run_dir: Path, index: int):
    import lerobot.policies.factory  # noqa: F401  (import-order segfault guard)
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    ds = LeRobotDataset("local/compare", root=str(run_dir), video_backend="pyav")
    x = ds[index]
    names = ds.meta.features["observation.state"]["names"]
    state = dict(zip(names, x["observation.state"].numpy().astype(float)))
    images = {}
    for k, v in x.items():
        if k.startswith("observation.images."):
            images[k.split(".")[-1]] = (v.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    return state, images, x.get("task")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", type=Path)
    ap.add_argument("--index", type=int, default=0, help="global frame index")
    ap.add_argument("--image", action="append", default=[], help="cam=path")
    ap.add_argument("--middle-reclock", type=float, default=None)
    ap.add_argument("--poses", default="", help="e.g. left=rest,right=rest,middle=rest")
    ap.add_argument("--no-distort", action="store_true")
    ap.add_argument("--out", type=Path, default=HERE / "outputs" / "compare")
    args = ap.parse_args()

    import cv2
    from sim_env import GiavaSim, middle_driver_to_urdf, named_pose_urdf

    held = dict(p.split("=") for p in args.poses.split(",") if p)
    sim = GiavaSim(distort=not args.no_distort)
    sim.reset(held_poses={k: v for k, v in held.items() if k != "right"},
              q_right=(named_pose_urdf("right", held["right"]) if "right" in held else None))

    real_images = {}
    if args.dataset is not None:
        state, real_images, task = load_dataset_frame(args.dataset, args.index)
        right = [state.get(f"right_{j}") for j in
                 ("waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate")]
        if None not in right:
            sim.set_right(np.array(right), state.get("right_gripper", 0.0))
        mid_names = ["middle_base", "middle_shoulder", "middle_upper_arm", "middle_upper_forearm",
                     "middle_lower_forearm", "middle_wrist", "middle_pan"]
        if all(n in state for n in mid_names):
            rc = args.middle_reclock if args.middle_reclock is not None else reclock_for_run(args.dataset)
            sim.set_held_pose("middle", middle_driver_to_urdf([state[n] for n in mid_names], rc))
        print(f"[compare] {args.dataset.name} frame {args.index}: {task}")
    for spec in args.image:
        cam, path = spec.split("=", 1)
        real_images[cam] = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)

    import mujoco
    mujoco.mj_forward(sim.model, sim.data)
    cams = [c for c in real_images if c in sim.camera_names]
    rendered = sim.render(cams)
    args.out.mkdir(parents=True, exist_ok=True)
    for c in cams:
        panel = overlay(real_images[c], rendered[c])
        p = args.out / f"{c}_compare.png"
        cv2.imwrite(str(p), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))
        print(f"[compare] {c}: {sim.cams[c].source} -> {p}")
    skipped = sorted(set(real_images) - set(cams))
    if skipped:
        print(f"[compare] no sim camera for: {skipped}")
    sim.close()


if __name__ == "__main__":
    main()
