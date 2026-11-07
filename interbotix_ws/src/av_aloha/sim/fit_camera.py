"""Fit a camera's pose from clicks on RECORDED frames, using fingertip FK.

    python sim/fit_camera.py --dataset <run_dir> --camera top_scene --click
    python sim/fit_camera.py --dataset <run_dir> --camera oak_left --click
    python sim/fit_camera.py --points outputs/clicks_top_scene.json --write

WHY THIS WORKS WITHOUT LAB TIME
===============================
Every recorded frame carries the right arm's joint state.  Forward
kinematics through giava.urdf puts the closed-fingertip TCP (127.5 mm along
gripper_base +z, touch-calibrated) at a known 3D point.  Click that point in
~10-20 frames spread over the workspace and at different heights, and the
camera pose is a least-squares problem: 6 unknowns, 2 equations per click.

Works for a camera on a moving link too.  For the OAK on the middle arm,
the unknown is the FIXED mount T_middle_camera_optical; each frame's
middle-arm joint state gives T_world_middle_camera, so the same clicks
constrain the mount.  (The wrist camera cannot be fitted from its own
fingertip -- the fingertip never moves in that image.)

HOW TO CLICK
============
Click the point midway between the two fingertips.  Keys: n = next frame
without clicking, u = undo last click, q = solve.  Pick frames where the
fingertips are clearly visible and the arm is not blurred; spread them
over left/right, near/far, and high/low -- points all at one height leave
the fit weak in depth (the report prints the spread).

WHAT TO TRUST
=============
The report gives reprojection RMS (px) and, for world cameras, the change
from the current pose.  FK itself is only good to ~1-1.5 cm (encoder-blind
compliance and servo droop, measured 2026-08-18), so a few px of residual
is the floor, not a fitting failure.  The lab anchor
(calibration/scene_extrinsics.py) is the independent check: if the two
disagree by more than ~1 cm, believe neither until you know why.
"""

from __future__ import annotations

## torch BEFORE numpy: in gym_av312, `import numpy` then `import lerobot.policies.factory`
## segfaults (2026-10-15); torch first does not.  Keep this the first import.
import torch  # noqa: F401

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")

import _giava_paths  # noqa: F401
import mujoco

HERE = Path(__file__).resolve().parent
CAMERAS_JSON = HERE / "params" / "cameras.json"
RIGHT = ("waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate")
MIDDLE = ["middle_base", "middle_shoulder", "middle_upper_arm", "middle_upper_forearm",
          "middle_lower_forearm", "middle_wrist", "middle_pan"]


def _T(rv_t):
    from scipy.spatial.transform import Rotation as R
    T = np.eye(4)
    T[:3, :3] = R.from_rotvec(rv_t[:3]).as_matrix()
    T[:3, 3] = rv_t[3:]
    return T


def _rv_t(T):
    from scipy.spatial.transform import Rotation as R
    return np.concatenate([R.from_matrix(T[:3, :3]).as_rotvec(), T[:3, 3]])


def frame_geometry(sim, state: dict, reclock: float):
    """(TCP world point, T_world_parent per camera parent) for one frame."""
    from sim_env import middle_driver_to_urdf
    sim.set_right(np.array([state[f"right_{j}"] for j in RIGHT]), state.get("right_gripper", 0.0))
    if all(n in state for n in MIDDLE):
        sim.set_held_pose("middle", middle_driver_to_urdf([state[n] for n in MIDDLE], reclock))
    mujoco.mj_kinematics(sim.model, sim.data)
    tcp = sim.data.site_xpos[sim.tcp_site].copy()
    parents = {}
    for name in ("middle_camera", "right_gripper_base"):
        b = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_BODY, name)
        T = np.eye(4)
        T[:3, :3] = sim.data.xmat[b].reshape(3, 3)
        T[:3, 3] = sim.data.xpos[b]
        parents[name] = T
    parents["world"] = np.eye(4)
    return tcp, parents


def solve(clicks, cam, parent: str, T0: np.ndarray):
    """Least-squares T_parent_optical from clicks [{uv, p_world, T_world_parent}]."""
    import sys
    sys.path.append(str(_giava_paths.AV_ALOHA / "reconstruction"))
    from camera import PinholeCamera
    from scipy.optimize import least_squares
    lens = PinholeCamera(name=cam.name, width=cam.width, height=cam.height, fx=cam.fx,
                         fy=cam.fy, cx=cam.cx, cy=cam.cy, model=cam.model, coeffs=cam.coeffs)
    uv = np.array([c["uv"] for c in clicks], float)
    ray = lens.unproject(uv)                       # normalised, distortion removed
    P = np.array([c["p_world"] for c in clicks], float)
    Twp = np.array([c["T_world_parent"] for c in clicks], float)
    f = 0.5 * (cam.fx + cam.fy)

    def resid(x):
        Tpo = _T(x)
        out = []
        for p, Tw, r in zip(P, Twp, ray):
            To_w = np.linalg.inv(Tw @ Tpo)
            pc = To_w[:3, :3] @ p + To_w[:3, 3]
            out.extend((pc[:2] / max(pc[2], 1e-3) - r) * f)
        return np.array(out)

    x0 = _rv_t(T0)
    sol = least_squares(resid, x0, loss="soft_l1", f_scale=3.0)
    r = sol.fun.reshape(-1, 2)
    per = np.linalg.norm(r, axis=1)
    return _T(sol.x), per


def click_session(run_dir: Path, camera: str, n_target: int, stride: int, start: int):
    import cv2
    from compare_real import load_dataset_frame
    import lerobot.policies.factory  # noqa: F401
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    total = LeRobotDataset("local/fit", root=str(run_dir), video_backend="pyav").meta.total_frames
    clicks, idx = [], start
    win = f"fit_camera {camera}: click midway between fingertips (n=next u=undo q=solve)"
    cv2.namedWindow(win)
    state_box = {}

    def on_mouse(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN:
            state_box["uv"] = (x, y)

    cv2.setMouseCallback(win, on_mouse)
    while len(clicks) < n_target and idx < total:
        state, images, _ = load_dataset_frame(run_dir, idx)
        img = cv2.cvtColor(images[camera], cv2.COLOR_RGB2BGR)
        state_box.clear()
        while True:
            show = img.copy()
            cv2.putText(show, f"frame {idx}  clicks {len(clicks)}/{n_target}", (8, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            if "uv" in state_box:
                cv2.circle(show, state_box["uv"], 5, (255, 0, 255), 2)
            cv2.imshow(win, show)
            k = cv2.waitKey(30) & 0xFF
            if "uv" in state_box:
                clicks.append({"index": idx, "uv": list(state_box["uv"]), "state": {k_: float(v) for k_, v in state.items()}})
                time.sleep(0.15)
                break
            if k == ord("n"):
                break
            if k == ord("u") and clicks:
                clicks.pop()
            if k == ord("q"):
                n_target = len(clicks)
                break
        idx += stride
    cv2.destroyAllWindows()
    return clicks


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", type=Path)
    ap.add_argument("--camera", default="top_scene")
    ap.add_argument("--click", action="store_true")
    ap.add_argument("--points", type=Path, help="saved clicks json to (re)solve")
    ap.add_argument("--n", type=int, default=15)
    ap.add_argument("--stride", type=int, default=211, help="frames between candidates")
    ap.add_argument("--start", type=int, default=100)
    ap.add_argument("--write", action="store_true", help="store the result in params/cameras.json")
    args = ap.parse_args()

    from sim_env import GiavaSim
    from compare_real import reclock_for_run
    import cameras as C

    if args.click:
        clicks = click_session(args.dataset, args.camera, args.n, args.stride, args.start)
        doc = {"dataset": str(args.dataset), "camera": args.camera, "clicks": clicks}
        out = HERE / "outputs" / f"clicks_{args.camera}_{time.strftime('%Y%m%d_%H%M%S')}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(doc, indent=1))
        print(f"[fit] saved {len(clicks)} clicks -> {out}")
    elif args.points:
        doc = json.loads(args.points.read_text())
    else:
        ap.error("--click (with --dataset) or --points")
    camera = doc["camera"]
    run = Path(doc["dataset"])
    clicks = doc["clicks"]
    if len(clicks) < 6:
        raise SystemExit(f"{len(clicks)} clicks; need at least 6 (15+ recommended)")

    sim = GiavaSim(render=False)
    sim.reset()
    cam = C.resolve_cameras([camera], verbose=False)[camera]
    parent = cam.parent
    rc = reclock_for_run(run)
    for c in clicks:
        tcp, parents = frame_geometry(sim, c["state"], rc)
        c["p_world"] = tcp.tolist()
        c["T_world_parent"] = parents[parent].tolist()
    P = np.array([c["p_world"] for c in clicks])
    sv = np.linalg.svd(P - P.mean(0), compute_uv=False) / np.sqrt(len(P))
    print(f"[fit] {len(clicks)} clicks; TCP spread (principal, mm): "
          + " x ".join(f"{v * 1000:.0f}" for v in sv))
    if sv[2] < 0.04:
        print("[fit]   ! points are nearly planar -- add clicks at clearly different heights")

    T, per = solve(clicks, cam, parent, cam.T_parent_optical)
    rms = float(np.sqrt(np.mean(per ** 2)))
    dT = np.linalg.inv(cam.T_parent_optical) @ T
    ang = np.degrees(np.arccos(np.clip((np.trace(dT[:3, :3]) - 1) / 2, -1, 1)))
    print(f"[fit] reprojection RMS {rms:.1f} px (max {per.max():.1f}); "
          f"moved {np.linalg.norm(dT[:3, 3]) * 1000:.0f} mm, {ang:.1f} deg from '{cam.source}'")
    for c, e in zip(clicks, per):
        flag = "  <-- check this click" if e > 3 * max(rms, 1.0) else ""
        print(f"    frame {c['index']:7d}  {e:5.1f} px{flag}")
    if args.write:
        db = json.loads(CAMERAS_JSON.read_text()) if CAMERAS_JSON.exists() else {"cameras": {}}
        db.setdefault("cameras", {})[camera] = {
            "parent": parent, "T_parent_optical": T.tolist(),
            "meta": {"note": f"fingertip clicks, {len(clicks)} pts, {rms:.1f} px",
                     "dataset": str(run), "date": time.strftime("%Y-%m-%d %H:%M")}}
        CAMERAS_JSON.write_text(json.dumps(db, indent=2))
        print(f"[fit] wrote {camera} -> {CAMERAS_JSON}  (rebuild the scene to use it)")


if __name__ == "__main__":
    main()
