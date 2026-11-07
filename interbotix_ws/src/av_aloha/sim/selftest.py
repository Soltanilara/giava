"""Hardware-free checks for the sim.  Run after any change to cameras.py,
actuator.py, build_scene.py or fit_camera.py:

    python sim/selftest.py

Each check prints PASS/FAIL with the number it measured.
"""

from __future__ import annotations

## torch BEFORE numpy: see sysid/trials.py (the pipeline checks import it)
import torch  # noqa: F401

import os
import sys

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")

import _giava_paths  # noqa: F401
import mujoco

RESULTS = []


def check(name, ok, detail):
    RESULTS.append(ok)
    print(f"  {'PASS' if ok else 'FAIL'}  {name}: {detail}")


def camera_projection():
    """A red sphere at known world points must render where the OpenCV
    pinhole model (cameras.project_world) says, for every camera.  This pins
    the principal-point sign and the MuJoCo<->OpenCV rotation."""
    import cameras as C
    from build_scene import build_spec
    pts = [np.array([0.0, -0.1, 0.02]), np.array([-0.25, 0.05, 0.10]), np.array([0.2, -0.25, 0.05])]

    def add_markers(spec):
        for i, p in enumerate(pts):
            spec.worldbody.add_geom(name=f"marker{i}", type=mujoco.mjtGeom.mjGEOM_SPHERE,
                                    size=[0.008, 0, 0], pos=p.tolist(), rgba=[1, 0, 0, 1],
                                    contype=0, conaffinity=0)
    spec = build_spec(task=add_markers, verbose=False)
    model = spec.compile()
    data = mujoco.MjData(model)
    for g in range(model.ngeom):          # only the markers stay visible
        if not (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith("marker"):
            model.geom_rgba[g, 3] = 0.0
    model.mat_rgba[:, 3] = 0.0
    ## flat, unlit markers: shading would darken the underside and bias the
    ## centroid upward, which reads as a fake projection error
    model.light_active[:] = 0
    model.vis.headlight.ambient[:] = 1.0
    model.vis.headlight.diffuse[:] = 0.0
    mujoco.mj_forward(model, data)
    r = mujoco.Renderer(model, 480, 640)
    cams = C.resolve_cameras(("top_scene", "low_scene"), verbose=False)
    worst = 0.0
    for name, cam in cams.items():
        cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, name)
        T = np.eye(4)
        T[:3, :3] = data.cam_xmat[cid].reshape(3, 3) @ C.R_CV_FROM_MJ
        T[:3, 3] = data.cam_xpos[cid]
        for i, p in enumerate(pts):
            for g in range(model.ngeom):
                nm = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
                if nm.startswith("marker"):
                    model.geom_rgba[g, 3] = 1.0 if nm == f"marker{i}" else 0.0
            r.update_scene(data, camera=name)
            img = r.render().astype(int)
            mask = (img[..., 0] > 120) & (img[..., 1] < 60) & (img[..., 2] < 60)
            if mask.sum() < 3:
                continue
            vv, uu = np.nonzero(mask)
            got = np.array([uu.mean(), vv.mean()])
            want = C.project_world(cam, T, p)[0]
            e = float(np.linalg.norm(got - want))
            if os.environ.get("SELFTEST_VERBOSE"):
                print(f"      {name} pt{i} got {got.round(1)} want {want.round(1)} ({mask.sum()} px)")
            worst = max(worst, e)
    r.close()
    check("render matches pinhole projection", worst < 1.5, f"worst {worst:.2f} px")


def fit_recovers_pose():
    import cameras as C
    from fit_camera import solve
    cam = C.resolve_cameras(("top_scene",), verbose=False)["top_scene"]
    rng = np.random.default_rng(0)
    T_true = cam.T_parent_optical
    P = np.stack([rng.uniform(-0.5, 0.0, 20), rng.uniform(-0.35, 0.2, 20), rng.uniform(0.0, 0.3, 20)], -1)
    uv = C.project_world(cam, T_true, P) + rng.normal(0, 0.5, (20, 2))
    clicks = [{"uv": u.tolist(), "p_world": p.tolist(), "T_world_parent": np.eye(4).tolist()}
              for u, p in zip(uv, P)]
    from scipy.spatial.transform import Rotation as R
    T0 = T_true.copy()
    T0[:3, :3] = R.from_rotvec([0.03, -0.04, 0.02]).as_matrix() @ T0[:3, :3]
    T0[:3, 3] += [0.03, -0.02, 0.04]
    cam.model, cam.coeffs = "none", ()
    T, per = solve(clicks, cam, "world", T0)
    err = np.linalg.norm(T[:3, 3] - T_true[:3, 3]) * 1000
    check("fit_camera recovers a perturbed pose", err < 5, f"{err:.1f} mm, rms {np.sqrt(np.mean(per**2)):.2f} px")


def servo_profile():
    from actuator import ServoBank, load_params, PROFILE_VEL_UNIT
    p = load_params()
    s = ServoBank(p)
    s.reset(np.zeros(6))
    s.set_goal(np.full(6, 1.0), 0.0)
    q = np.zeros(6)
    vmax = 0.0
    for k in range(1, 2001):        # pure profile, perfect tracking
        s.torque(q, np.zeros(6), k * 1e-3, 1e-3)
        vmax = max(vmax, float(np.max(np.abs(s.v_des))))
    cap = p["registers"]["Profile_Velocity"] * PROFILE_VEL_UNIT
    check("profile reaches goal", np.allclose(s.p_des, 1.0, atol=1e-6), f"p_des {s.p_des[0]:.4f}")
    check("profile respects velocity cap", vmax <= cap + 1e-9, f"peak {vmax:.3f} vs cap {cap:.3f} rad/s")


def sim_holds_pose():
    from sim_env import GiavaSim, named_pose_urdf
    sim = GiavaSim(render=False)
    obs = sim.reset()
    q0 = named_pose_urdf("right", "forward")
    err = np.abs(obs["state"][:6] - q0)
    check("arm settles near FORWARD under gravity", err.max() < 0.1,
          f"max droop {err.max():.3f} rad (joint {int(err.argmax())})")
    goal = q0.copy()
    goal[0] += 0.3
    for _ in range(50):
        obs = sim.step(np.concatenate([goal, [0.0]]), render=False)
    check("waist step of 0.3 rad tracks within 1 s", abs(obs["state"][0] - goal[0]) < 0.02,
          f"error {abs(obs['state'][0] - goal[0]):.4f} rad")


def middle_pose_frame():
    from sim_env import named_pose_urdf
    q = named_pose_urdf("middle", "rest")
    check("middle rest waist in URDF frame is near 0 (re-clocked)", abs(q[0]) < 0.1, f"{q[0]:+.3f} rad")


# ---------------------------------------------------------------------- #
# the data pipeline (generate -> render_dataset -> eval_policy)
# ---------------------------------------------------------------------- #
def _pool_cfg(dr="full"):
    import cameras as C
    from tasks.peg_insertion import PegInsertion
    return {"task_params": {k: v for k, v in vars(PegInsertion()).items() if not k.startswith("_")},
            "dr": dr, "control_hz": 50.0, "camera_set": list(C.DEFAULT_SET)}


def replay_render_exact():
    """render_dataset makes images from stored qpos after reset(seed).  They
    must equal what a live rollout renders at the same tick, with the
    heaviest domain randomisation (noise, JPEG, textures)."""
    from generate import build_sim
    from tasks.expert import PegExpert
    cams = ["top_scene", "right_wrist"]
    sim, task = build_sim(_pool_cfg("full"), render=True, image_size=(240, 320))
    sim.render_names = cams
    obs = sim.reset(seed=3)
    fp = sim.fingerprint()
    ex = PegExpert(sim, task, np.random.default_rng(3), style="clean")
    live, qpos = [], []
    for k in range(40):
        live.append(obs["images"])
        qpos.append(sim.data.qpos.copy())
        ex.act(obs)
        obs = sim.step(ex.executed)
    sim2, _ = build_sim(_pool_cfg("full"), render=True, image_size=(240, 320))
    sim2.reset(seed=3)
    same_fp = sim2.fingerprint() == fp
    worst = max(int(np.abs(sim2.render_state(qpos[k], k, cams)[c].astype(int) - live[k][c].astype(int)).max())
                for k in (0, 17, 39) for c in cams)
    ## <= 1, not 0: two GL contexts rasterise the same scene up to one
    ## grey level apart (measured 2026-11-02: raw render, before any
    ## postprocess, differs by exactly 1 between contexts and by 0 within one)
    check("replay render == live render (dr full)", same_fp and worst <= 1,
          f"fingerprint {'same' if same_fp else 'DIFFERENT'}, max pixel diff {worst} (GL allows 1)")
    sim.close(); sim2.close()


def generation_deterministic():
    """Same seed, same pool settings -> the same trajectory."""
    from generate import build_sim
    from tasks.expert import PegExpert

    def run():
        sim, task = build_sim(_pool_cfg("light"))
        obs = sim.reset(seed=11)
        ex = PegExpert(sim, task, np.random.default_rng([11, 7]), style="clean")
        q = []
        for _ in range(300):
            ex.act(obs)
            obs = sim.step(ex.executed, render=False)
            q.append(sim.data.qpos.copy())
        return np.array(q)
    a, b = run(), run()
    check("generation is deterministic per seed", np.array_equal(a, b), f"max |dq| {np.abs(a - b).max():.2e}")


def takeover_recovers():
    """The intervener has to cope with whatever a policy leaves behind.
    Drive the expert part-way, then a 'bad policy' for 1.5 s (a drifting
    command, sometimes opening the gripper), then takeover().  Scenes where
    the peg ends up lying on its side are unrecoverable by design."""
    from generate import build_sim
    from tasks.expert import PegExpert, IK
    sim, task = build_sim(_pool_cfg("none"))
    ok = n = fallen = 0
    for seed in range(12):
        rng = np.random.default_rng(seed)
        obs = sim.reset(seed=seed)
        ex = PegExpert(sim, task, np.random.default_rng(seed), style="clean")
        t_bad = int(rng.uniform(3, 15) * 50)
        for _ in range(t_bad):
            ex.act(obs)
            obs = sim.step(ex.executed, render=False)
            if ex.done:
                break
        ik = IK(sim)
        cmd = ex.executed.copy()
        p, R = ik.fk(cmd[:6])
        drift = rng.normal(0, 1, 3) * [1, 1, 0.3]
        drift *= rng.uniform(0.02, 0.05) / np.linalg.norm(drift)
        grip = 0.0 if rng.random() < 0.3 else cmd[6]
        for k in range(75):
            q, _ = ik.solve(cmd[:6], p + drift * (k + 1) / 75, R, iters=20)
            cmd = np.concatenate([q, [grip]])
            obs = sim.step(cmd, render=False)
        ex.takeover(obs, cmd)
        for _ in range(45 * 50):
            if ex.done:
                break
            ex.act(obs)
            obs = sim.step(ex.executed, render=False)
        if "unrecoverable" in ex.events:
            fallen += 1
            continue
        n += 1
        ok += obs["privileged"]["success"]
    check("expert recovers after a bad-policy takeover", n > 0 and ok >= 0.75 * n,
          f"{ok}/{n} recoverable scenes succeeded ({fallen} unrecoverable: peg fell over)")


def dataset_schema_matches_real():
    """A sim dataset must carry the real recorder's keys, names and dtypes
    (images at their own size), so training and rollout code read both."""
    import dataset as D
    from render_dataset import build_features
    from tasks.peg_insertion import PegInsertion
    cams = ["top_scene", "low_scene", "right_wrist"]
    real = D.build_dataset_features("right", cams)
    sim = build_features(cams, (240, 320), PegInsertion.ENV_STATE_NAMES)
    extra = set(sim) - set(real)
    diff = [k for k in real if k not in sim or {**real[k], "shape": None} != {**sim[k], "shape": None}
            or ("images" not in k and tuple(real[k]["shape"]) != tuple(sim[k]["shape"]))]
    check("sim dataset schema == real recorder's (+ env state)", not diff and extra == {"observation.environment_state"},
          f"differs: {diff or 'none'}, extra: {sorted(extra)}")


def seed_splits_disjoint():
    import trajectory as TR
    ok = 0 < TR.VAL_SEED_BASE < TR.TEST_SEED_BASE
    check("train / val / test seed ranges are disjoint", ok,
          f"train < {TR.VAL_SEED_BASE}, val {TR.VAL_SEED_BASE}+, test {TR.TEST_SEED_BASE}+")


if __name__ == "__main__":
    for fn in (camera_projection, fit_recovers_pose, servo_profile, sim_holds_pose, middle_pose_frame,
               replay_render_exact, generation_deterministic, takeover_recovers, dataset_schema_matches_real,
               seed_splits_disjoint):
        print(fn.__name__)
        try:
            fn()
        except Exception as exc:
            check(fn.__name__, False, f"{type(exc).__name__}: {exc}")
    print(f"\n{sum(RESULTS)}/{len(RESULTS)} passed")
    sys.exit(0 if all(RESULTS) else 1)
