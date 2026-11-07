"""Fit the right wrist camera's mount from recorded frames, by matching the
black finger silhouettes.  No lab time, no calibration board.

    python sim/fit_wrist_camera.py --dataset <run_dir>            # fit, write params/cameras.json
    python sim/fit_wrist_camera.py --dataset <run_dir> --no-write # just report

WHY THIS WORKS
==============
The wrist camera is bolted to right_gripper_base, and the fingers move
only along their rail -- so in the wrist image the fingers' silhouette
depends on exactly two things: the camera mount (6 unknowns, constant) and
the gripper opening (recorded in every frame).  The fingers are black on a
light wooden table, so the real silhouette is a threshold.  Render the
sim's finger silhouette from a candidate mount at each frame's recorded
opening, compare, and adjust the mount until they overlap best.

Frames are picked at different gripper openings (open, half, closed): the
fingers moving apart and together is what pins the depth, which a single
frame cannot.

LIMITS
======
Only finger geometry that is in giava.urdf can match.  The overlay written
next to the result shows real (white) vs sim (magenta) per frame -- look at
it: if a real part (e.g. the finger carriages) has no sim counterpart, the
fit trades it off against the parts that do exist.
"""

from __future__ import annotations

## torch BEFORE numpy: see sysid/trials.py
import torch  # noqa: F401

import argparse
import json
import time
from pathlib import Path

import numpy as np

import _giava_paths  # noqa: F401
import mujoco

import cameras as C

HERE = Path(__file__).resolve().parent
CAMERAS_JSON = HERE / "params" / "cameras.json"
FINGER_BODIES = ("right_left_finger_link", "right_right_finger_link")


def real_mask(img):
    """Black fingers on light wood: dark, desaturated, connected to the bottom edge."""
    import cv2
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    ## dark GREY under the lab lights, not black: V < 110 (wood is ~170-230)
    m = ((hsv[..., 2] < 110) & (hsv[..., 1] < 110)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    keep = np.zeros_like(m)
    H = m.shape[0]
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if y + h >= H - 2 and area > 1500:          # touches the bottom: a finger
            keep[lab == i] = 1
    return keep.astype(bool)


def pick_frames(run_dir, n):
    """n frames spread over gripper openings, across episodes."""
    import lerobot.policies.factory  # noqa: F401
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    ds = LeRobotDataset("local/wrist", root=str(run_dir), video_backend="pyav")
    names = ds.meta.features["observation.state"]["names"]
    gi = names.index("right_gripper")
    st = np.stack(ds.hf_dataset.with_format("numpy")["observation.state"])
    g = st[:, gi]
    targets = np.linspace(np.percentile(g, 2), np.percentile(g, 98), n)
    rng = np.random.default_rng(0)
    idx = []
    for tgt in targets:
        cand = np.nonzero(np.abs(g - tgt) < 0.05)[0]
        if len(cand):
            idx.append(int(rng.choice(cand)))
    out = []
    for i in idx:
        x = ds[i]
        img = (x["observation.images.right_wrist"].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        out.append({"index": i, "gripper": float(g[i]), "img": img, "mask": real_mask(img)})
    return out


class SilhouetteRenderer:
    def __init__(self):
        from sim_env import GiavaSim
        self.sim = GiavaSim(camera_names=("right_wrist",), distort=False)
        self.sim.reset()
        m = self.sim.model
        self.cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "right_wrist")
        bodies = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in FINGER_BODIES}
        self.finger_geoms = np.array([g for g in range(m.ngeom) if m.geom_bodyid[g] in bodies
                                      and m.geom_group[g] == 2])            # visual meshes
        self.r = mujoco.Renderer(m, 480, 640)
        self.r.enable_segmentation_rendering()
        self.cam = self.sim.cams["right_wrist"]
        self.dist = C.Distorter(self.cam)

    def set_mount(self, T_parent_optical):
        from scipy.spatial.transform import Rotation as R
        Rm = T_parent_optical[:3, :3] @ C.R_CV_FROM_MJ
        q = R.from_matrix(Rm).as_quat()
        self.sim.model.cam_pos[self.cid] = T_parent_optical[:3, 3]
        self.sim.model.cam_quat[self.cid] = [q[3], q[0], q[1], q[2]]

    def mask(self, gripper_angle):
        import cv2
        self.sim.set_right(self.sim.privileged()["q_true"], gripper_angle)
        mujoco.mj_forward(self.sim.model, self.sim.data)
        self.r.update_scene(self.sim.data, camera="right_wrist")
        seg = self.r.render()[..., 0]
        m = np.isin(seg, self.finger_geoms).astype(np.uint8)
        if not self.dist.identity:
            m = cv2.remap(m, self.dist.map_x, self.dist.map_y, cv2.INTER_NEAREST)
        return m.astype(bool)


def _T(x, T0):
    from scipy.spatial.transform import Rotation as R
    dT = np.eye(4)
    dT[:3, :3] = R.from_rotvec(x[:3]).as_matrix()
    dT[:3, 3] = x[3:]
    return T0 @ dT          # perturb in the camera's own frame


def main():
    import cv2
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--no-write", action="store_true")
    args = ap.parse_args()

    frames = pick_frames(args.dataset, args.frames)
    print(f"[wrist] {len(frames)} frames, gripper angles "
          + ", ".join(f"{f['gripper']:.2f}" for f in frames))
    sr = SilhouetteRenderer()
    T0 = C._wrist_nominal()

    def iou_all(T):
        sr.set_mount(T)
        ious = []
        for f in frames:
            s = sr.mask(f["gripper"])
            inter = np.logical_and(s, f["mask"]).sum()
            union = np.logical_or(s, f["mask"]).sum()
            ious.append(inter / max(union, 1))
        return np.array(ious)

    def cost(x):
        return 1.0 - float(iou_all(_T(x, T0)).mean())

    from scipy.optimize import minimize
    before = iou_all(T0)
    print(f"[wrist] nominal mount: mean IoU {before.mean():.3f}")
    best = None
    ## a few starts: the silhouette cost has local minima
    for start in ([0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0.03], [0, 0, 0, 0, 0.02, 0.03],
                  [0, 0, 0, 0, -0.02, 0.03]):
        sol = minimize(cost, np.array(start, float), method="Powell",
                       bounds=[(-0.5, 0.5)] * 3 + [(-0.08, 0.08)] * 3,
                       options={"maxfev": 800, "xtol": 1e-4, "ftol": 1e-5})
        if best is None or sol.fun < best.fun:
            best = sol
    T = _T(best.x, T0)
    after = iou_all(T)
    ang = np.degrees(np.linalg.norm(best.x[:3]))
    print(f"[wrist] fitted mount: mean IoU {after.mean():.3f} (per frame "
          + " ".join(f"{v:.2f}" for v in after) + f"); moved {np.linalg.norm(best.x[3:]) * 1000:.1f} mm, {ang:.1f} deg")

    out_dir = HERE / "outputs" / "wrist_fit"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for T_, tag in ((T0, "nominal"), (T, "fitted")):
        sr.set_mount(T_)
        tiles = []
        for f in frames[:4]:
            s = sr.mask(f["gripper"])
            vis = (f["img"] * 0.6).astype(np.uint8)
            vis[f["mask"]] = (255, 255, 255)
            vis[s & ~f["mask"]] = (255, 0, 255)
            vis[s & f["mask"]] = (120, 255, 120)
            cv2.putText(vis, f"{tag} g={f['gripper']:.2f}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            tiles.append(vis)
        rows.append(np.concatenate(tiles, 1))
    p = out_dir / f"overlay_{time.strftime('%Y%m%d_%H%M%S')}.png"
    cv2.imwrite(str(p), cv2.cvtColor(cv2.resize(np.concatenate(rows, 0), None, fx=0.5, fy=0.5), cv2.COLOR_RGB2BGR))
    print(f"[wrist] overlay (white = real only, magenta = sim only, green = both) -> {p}")

    if not args.no_write and after.mean() > before.mean():
        db = json.loads(CAMERAS_JSON.read_text()) if CAMERAS_JSON.exists() else {"cameras": {}}
        db.setdefault("cameras", {})["right_wrist"] = {
            "parent": "right_gripper_base", "T_parent_optical": T.tolist(),
            "meta": {"note": f"finger-silhouette fit, IoU {before.mean():.2f} -> {after.mean():.2f}",
                     "dataset": str(args.dataset), "frames": [f["index"] for f in frames],
                     "date": time.strftime("%Y-%m-%d %H:%M")}}
        CAMERAS_JSON.write_text(json.dumps(db, indent=2))
        print(f"[wrist] wrote right_wrist -> {CAMERAS_JSON}")


if __name__ == "__main__":
    main()
