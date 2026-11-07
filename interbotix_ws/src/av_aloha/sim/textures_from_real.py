"""Cut real textures out of real frames: the table top and the lab backdrop.

    python sim/textures_from_real.py                       # 2026-10-11 calibration frames (default)
    python sim/textures_from_real.py --top "<glob>" --low "<glob>"
    python sim/textures_from_real.py --dataset <run_dir> --n 80

HOW
===
The table is a plane at z = 0 and the camera poses are known (cameras.py),
so every table texel (x, y, 0) projects to a pixel in every top_scene frame
through the real lens model.  Sampling that pixel in many frames and taking
the per-texel MEDIAN removes anything that moves -- arms, hands, the
chessboard, objects -- and leaves the wood.  Texels nothing ever saw
uncovered keep the procedural wood underneath.

The backdrop is the same trick on a vertical plane: the far wall of the
sim room, placed at the real shelving's distance, sampled from low_scene
(which looks straight at it) and top_scene (which sees its lower part over
the far edge of the table).

The camera pose must be right for this to work: a pose that is off by 2 cm
smears the strip pattern by 2 cm.  Re-run after fit_camera.py or the lab
anchor changes the pose; build_scene.py picks up textures/real/ on the
next build, and domain_rand.py uses them as the "realistic" end of its range.

Writes textures/real/table/table_<stamp>.png, textures/real/backdrop/far_<stamp>.png
and a coverage map next to each (white = seen in enough frames).
"""

from __future__ import annotations

## torch BEFORE numpy: see sysid/trials.py
import torch  # noqa: F401

import argparse
import glob
import os
import sys
import time
from pathlib import Path

import numpy as np

import os
os.environ.setdefault("MUJOCO_GL", "egl")   # headless; unset it for the viewer

import _giava_paths  # noqa: F401

import cameras as C
import textures as T

HERE = Path(__file__).resolve().parent
CAL = _giava_paths.AV_ALOHA / "calibration" / "data"
DEFAULT_TOP = [str(CAL / "scene_views/top_scene_low_scene_20261011_161847/images/*_top_scene.png"),
               str(CAL / "measurements/pose_test_cube_20261011_*/cube_hsv_*/*_top_scene.png")]
DEFAULT_LOW = [str(CAL / "scene_views/top_scene_low_scene_20261011_161847/images/*_low_scene.png"),
               str(CAL / "measurements/pose_test_cube_20261011_*/cube_hsv_*/*_low_scene.png")]


def _lens(cam):
    sys.path.append(str(_giava_paths.AV_ALOHA / "reconstruction"))
    from camera import PinholeCamera
    return PinholeCamera(name=cam.name, width=cam.width, height=cam.height, fx=cam.fx, fy=cam.fy,
                         cx=cam.cx, cy=cam.cy, model=cam.model, coeffs=cam.coeffs)


def sim_segmentation(cam_name, keep_geoms, poses=None):
    """Boolean image (real lens model): True where the SIM, from this camera,
    sees one of `keep_geoms`.  Everything else -- arms, frame, plates -- is
    static in the real frames too, so a median cannot remove it; this mask
    does.  Arms are put at their named poses (default: all at rest)."""
    import cv2
    import mujoco
    from sim_env import GiavaSim, named_pose_urdf
    poses = poses or {"left": "rest", "middle": "rest", "right": "rest"}
    sim = GiavaSim(camera_names=(cam_name,), distort=False)
    sim.reset(q_right=named_pose_urdf("right", poses["right"]),
              held_poses={k: v for k, v in poses.items() if k != "right"})
    r = mujoco.Renderer(sim.model, 480, 640)
    r.enable_segmentation_rendering()
    r.update_scene(sim.data, camera=cam_name)
    seg = r.render()[..., 0]
    r.close()
    keep_ids = [mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_GEOM, g) for g in keep_geoms]
    mask = np.isin(seg, keep_ids).astype(np.uint8)
    d = C.Distorter(sim.cams[cam_name])
    if not d.identity:
        mask = cv2.remap(mask, d.map_x, d.map_y, cv2.INTER_NEAREST)
    ## the real arms are only roughly at these poses: shrink the keep-region
    mask = cv2.erode(mask, np.ones((13, 13), np.uint8))
    sim.close()
    return mask.astype(bool)


def board_samples(img, seen, band=32, min_len=96):
    """Fully-seen horizontal bands of real wood: (band x L) crops."""
    out = []
    H, W = seen.shape
    for r0 in range(0, H - band, band // 2):
        ok = seen[r0:r0 + band].all(0)
        c = 0
        while c < W:
            if not ok[c]:
                c += 1
                continue
            c1 = c
            while c1 < W and ok[c1]:
                c1 += 1
            if c1 - c >= min_len:
                out.append(img[r0:r0 + band, c:c1])
            c = c1
    return out


def synth_table(samples, shape, rng, band=32):
    """A butcher-block top assembled from real board samples: bands one
    strip tall, each filled end to end with random real crops (random
    length, random horizontal flip, slight tone change per board)."""
    H, W = shape
    out = np.zeros((H, W, 3), np.float32)
    for r0 in range(0, H, band):
        c = 0
        while c < W:
            smp = samples[int(rng.integers(len(samples)))]
            L = int(min(smp.shape[1], rng.integers(96, 360), W - c))
            s0 = int(rng.integers(0, smp.shape[1] - L + 1))
            piece = smp[:, s0:s0 + L].astype(np.float32)
            if rng.random() < 0.5:
                piece = piece[:, ::-1]
            piece = piece * rng.normal(1.0, 0.05)
            h = min(band, H - r0)
            out[r0:r0 + h, c:c + L] = piece[:h]
            c += L
        out[r0:r0 + 1] *= 0.9               # glue line between strips
    return np.clip(out, 0, 255).astype(np.uint8)


def plane_texture(frames, cam, corners_world, out_hw, min_frames=5, keep_mask=None):
    """Median texture of the planar quad `corners_world` (4x3: texture
    top-left, top-right, bottom-right, bottom-left) over `frames`."""
    import cv2
    H, W = out_hw
    lens = _lens(cam)
    c = np.asarray(corners_world, float)
    u, v = np.meshgrid((np.arange(W) + 0.5) / W, (np.arange(H) + 0.5) / H)
    top = c[0] + u[..., None] * (c[1] - c[0])
    bot = c[3] + u[..., None] * (c[2] - c[3])
    P = top + v[..., None] * (bot - top)                 # (H, W, 3) world points
    Tco = np.linalg.inv(cam.T_parent_optical)
    pc = P.reshape(-1, 3) @ Tco[:3, :3].T + Tco[:3, 3]
    uv = lens.project(pc).reshape(H, W, 2).astype(np.float32)
    valid = (np.isfinite(uv).all(-1) & (uv[..., 0] >= 0) & (uv[..., 0] < cam.width - 1)
             & (uv[..., 1] >= 0) & (uv[..., 1] < cam.height - 1))
    if keep_mask is not None:
        ui = np.clip(np.nan_to_num(uv[..., 0]).astype(int), 0, cam.width - 1)
        vi = np.clip(np.nan_to_num(uv[..., 1]).astype(int), 0, cam.height - 1)
        valid &= keep_mask[vi, ui]
    uv[~valid] = -1
    stack = []
    for f in frames:
        s = cv2.remap(f, uv[..., 0], uv[..., 1], cv2.INTER_LINEAR, borderValue=(0, 0, 0))
        stack.append(s)
    stack = np.stack(stack).astype(np.float32)
    med = np.median(stack, axis=0)
    ## pixels whose colour varies wildly across frames were mostly covered
    ## by moving things; mark them unseen
    spread = np.median(np.abs(stack - med[None]), axis=0).mean(-1)
    seen = valid & (spread < 25) & (len(frames) >= min_frames)
    return med.astype(np.uint8), seen


def load_frames(globs, limit=None):
    import cv2
    paths = sorted({p for g in globs for p in glob.glob(g)})
    if limit:
        paths = paths[:: max(1, len(paths) // limit)]
    return [cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB) for p in paths], paths


def dataset_frames(run_dir, cam, n):
    import lerobot.policies.factory  # noqa: F401
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    ds = LeRobotDataset("local/tex", root=str(run_dir), video_backend="pyav")
    idx = np.linspace(0, len(ds) - 1, n).astype(int)
    key = f"observation.images.{cam}"
    return [(ds[int(i)][key].permute(1, 2, 0).numpy() * 255).astype(np.uint8) for i in idx]


def main():
    import cv2
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--top", nargs="*", default=DEFAULT_TOP)
    ap.add_argument("--low", nargs="*", default=DEFAULT_LOW)
    ap.add_argument("--dataset", type=Path)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--variants", type=int, default=8, help="synthesised table textures")
    ap.add_argument("--far-wall-y", type=float, default=-1.25,
                    help="world y of the shelving plane behind the table (estimate)")
    args = ap.parse_args()

    from build_scene import load_scene_cfg
    cfg = load_scene_cfg()
    tb = cfg["table"]
    cams = C.resolve_cameras(("top_scene", "low_scene"))
    if args.dataset:
        top = dataset_frames(args.dataset, "top_scene", args.n)
        low = dataset_frames(args.dataset, "low_scene", args.n)
        src = str(args.dataset)
    else:
        top, tp = load_frames(args.top)
        low, lp = load_frames(args.low)
        src = f"{len(tp)} top + {len(lp)} low stills"
    print(f"[textures] {len(top)} top_scene and {len(low)} low_scene frames ({src})")
    stamp = time.strftime("%Y%m%d_%H%M%S")

    ## TABLE.  Texture rows run along -y (far edge at the top of the image),
    ## columns along -x, matching how MuJoCo lays a 2D texture on the box's
    ## +z face; selftest-by-eye: compare_real.py overlay.
    x0, x1, y0, y1 = tb["x_min"], tb["x_max"], tb["y_min"], tb["y_max"]
    corners = [[x0, y1, 0], [x1, y1, 0], [x1, y0, 0], [x0, y0, 0]]
    keep = sim_segmentation("top_scene", ["table"])
    tex, seen = plane_texture(top, cams["top_scene"], corners, T.TABLE_TEX, keep_mask=keep)
    ## Keep only WOOD-coloured texels.  The segmentation mask catches the
    ## arms where the sim's rest pose matches the real one; a colour test
    ## catches the rest (frame bars, cables, the OAK, paper, the board's
    ## margin), which a row fill would otherwise stretch into streaks.
    hsv = cv2.cvtColor(tex, cv2.COLOR_RGB2HSV)
    wood = ((hsv[..., 0] >= 5) & (hsv[..., 0] <= 28) & (hsv[..., 1] >= 35)
            & (hsv[..., 1] <= 170) & (hsv[..., 2] >= 110))
    seen &= wood
    seen = cv2.morphologyEx(seen.astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    seen = cv2.erode(seen, np.ones((5, 5), np.uint8)).astype(bool)
    samples = board_samples(tex, seen)
    if len(samples) < 5:
        raise SystemExit(f"only {len(samples)} clean wood samples -- check the camera pose "
                         f"(compare_real.py) before cutting textures")
    rng = np.random.default_rng(0)
    cov = seen.mean()
    for i in range(args.variants):
        out = cv2.GaussianBlur(synth_table(samples, T.TABLE_TEX, rng), (3, 3), 0)
        p = T.write_png(T.REAL_DIR / "table" / f"table_{stamp}_{i}.png", out)
    T.write_png(T.REAL_DIR / "table" / f"source_{stamp}.png", tex)
    T.write_png(T.REAL_DIR / "table" / f"coverage_{stamp}.png",
                (np.repeat(seen[..., None], 3, -1) * 255).astype(np.uint8))
    print(f"[textures] table: {cov:.0%} of texels clean wood, {len(samples)} board samples, "
          f"{args.variants} tables -> {p.parent}")

    ## FAR WALL / SHELVING, from low_scene (and top_scene where it sees it)
    rm = cfg["room"]
    fz, H = rm["floor_z"], rm["height"]
    wall = [[rm["half_x"], args.far_wall_y, fz + H], [-rm["half_x"], args.far_wall_y, fz + H],
            [-rm["half_x"], args.far_wall_y, fz], [rm["half_x"], args.far_wall_y, fz]]
    w_low, s_low = plane_texture(low, cams["low_scene"], wall, T.WALL_TEX, min_frames=3,
                                 keep_mask=sim_segmentation("low_scene", ["wall_far"]))
    w_top, s_top = plane_texture(top, cams["top_scene"], wall, T.WALL_TEX, min_frames=3,
                                 keep_mask=sim_segmentation("top_scene", ["wall_far"]))
    wtex = np.where(s_low[..., None], w_low, np.where(s_top[..., None], w_top,
                                                      T.lab_backdrop(np.random.default_rng(1))))
    p = T.write_png(T.REAL_DIR / "backdrop" / f"far_{stamp}.png", wtex)
    print(f"[textures] far wall: {(s_low | s_top).mean():.0%} seen -> {p}")
    print("[textures] rebuild to use them: python sim/build_scene.py "
          "(and check with compare_real.py)")


if __name__ == "__main__":
    main()
