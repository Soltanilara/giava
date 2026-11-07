"""Domain randomisation for GiavaSim, centred on the measured rig.

    sim = GiavaSim(task=..., domain_rand=DomainRandomizer("full"))
    python sim/domain_rand.py --level full --n 12     # contact sheet of 12 resets

The idea is to randomise AROUND the real rig rather than replace it: the
"realistic" end of every range is the measured value (real table texture,
fitted camera pose, fitted actuator params), and the level sets how far
from it an episode can land.

    none    the measured rig, no randomisation
    light   real textures, +-25 % lighting, +-5 mm / 0.5 deg cameras,
            +-5 % actuator params, mild sensor noise.  A sim-to-real check.
    full    textures real/procedural/random, lighting colour and direction,
            +-1.5 cm / 1.5 deg cameras, +-2 % focal length, +-15 % actuator
            params, latency +-5 ms, image noise / blur / white balance /
            JPEG.  What to train a policy on.

Everything is sampled once per episode in on_reset (sensor noise is fresh
per frame).  Nothing recompiles: textures are rewritten in model.tex_data
and re-uploaded to the renderer, the rest are model fields.

What is randomised, and why each matters for this rig:
  textures   table wood, far wall (the shelving in top_scene / low_scene /
             OAK), side walls.  The table is the background of every
             manipulation image.
  materials  frame and arm brightness: black anodised parts look grey or
             black depending on light.
  lighting   the lab's fluorescent banks: intensity, colour temperature,
             position, shadows on/off, ambient.
  cameras    pose and focal length: the fitted poses are good to ~1 cm, and
             the wrist mount was never hand-eye calibrated.
  actuator   torque_scale, armature, friction, damping, latency around the
             fitted values: the same arm on a warm vs cold afternoon.
  image      gain, gamma, white balance, noise, blur, compression: D405
             auto-exposure and the AV1-encoded dataset videos.
"""

from __future__ import annotations

import copy
import io
from typing import Dict, Optional

import numpy as np

import _giava_paths  # noqa: F401
import mujoco

import textures as T

LEVELS = {
    "none": dict(p_real_tex=1.0, p_random_tex=0.0, light=0.0, light_tint=0.0, light_move=0.0,
                 cam_pos=0.0, cam_rot_deg=0.0, focal=0.0, act=0.0, latency=0.0,
                 gain=0.0, gamma=0.0, wb=0.0, noise=0.0, blur=0.0, jpeg=0.0, mat=0.0),
    "light": dict(p_real_tex=1.0, p_random_tex=0.0, light=0.25, light_tint=0.03, light_move=0.2,
                  cam_pos=0.005, cam_rot_deg=0.5, focal=0.005, act=0.05, latency=0.002,
                  gain=0.08, gamma=0.05, wb=0.03, noise=2.0, blur=0.3, jpeg=0.3, mat=0.15),
    "full": dict(p_real_tex=0.5, p_random_tex=0.2, light=0.5, light_tint=0.10, light_move=0.6,
                 cam_pos=0.015, cam_rot_deg=1.5, focal=0.02, act=0.15, latency=0.005,
                 gain=0.20, gamma=0.15, wb=0.08, noise=5.0, blur=0.6, jpeg=0.6, mat=0.4),
}


class DomainRandomizer:
    def __init__(self, level: str = "full", **overrides):
        self.level = level
        self.cfg = dict(LEVELS[level], **overrides)
        self._nominal = None
        self._real_tables = [T.load_resized(p, T.TABLE_TEX) for p in T.real_textures("table")]
        self._real_far = [T.load_resized(p, T.WALL_TEX)[:, ::-1] for p in T.real_textures("backdrop")]
        self.episode = {}

    # ------------------------------------------------------------------ #
    def _capture_nominal(self, sim):
        m = sim.model
        self._nominal = dict(
            mat_rgba=m.mat_rgba.copy(), light_pos=m.light_pos.copy(), light_dir=m.light_dir.copy(),
            light_diffuse=m.light_diffuse.copy(), light_castshadow=m.light_castshadow.copy(),
            headlight=m.vis.headlight.ambient.copy(), cam_pos=m.cam_pos.copy(),
            cam_quat=m.cam_quat.copy(), cam_intrinsic=m.cam_intrinsic.copy(),
            geom_rgba=m.geom_rgba.copy(), act_params=copy.deepcopy(sim.act_params),
            dof_armature=m.dof_armature.copy(), dof_frictionloss=m.dof_frictionloss.copy(),
            dof_damping=m.dof_damping.copy())

    def _set_texture(self, sim, name, img):
        m = sim.model
        tid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_TEXTURE, name)
        if tid < 0:
            return
        h, w = m.tex_height[tid], m.tex_width[tid]
        if img.shape[:2] != (h, w):
            import cv2
            img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
        adr = m.tex_adr[tid]
        m.tex_data[adr:adr + h * w * 3] = np.ascontiguousarray(img[::-1]).reshape(-1)
        if sim._renderer is not None:
            mujoco.mjr_uploadTexture(m, sim._renderer._mjr_context, tid)

    def _pick_texture(self, rng, real, procedural, shape):
        c = self.cfg
        u = rng.random()
        if real and u < c["p_real_tex"]:
            img = real[int(rng.integers(len(real)))]
        elif u < c["p_real_tex"] + c["p_random_tex"]:
            img = T.random_pattern(rng, shape)
        else:
            img = procedural(rng, shape)
        if c["mat"]:
            img = np.clip(img.astype(np.float32) * rng.normal(1, c["mat"] * 0.3, 3), 0, 255).astype(np.uint8)
        return img

    # ------------------------------------------------------------------ #
    def on_reset(self, sim, rng: np.random.Generator):
        if self._nominal is None:
            self._capture_nominal(sim)
        n, c, m = self._nominal, self.cfg, sim.model
        if self.level == "none":
            return

        ## textures
        self._set_texture(sim, "tex_table", self._pick_texture(
            rng, self._real_tables, lambda r, s: T.wood(r, s), T.TABLE_TEX))
        self._set_texture(sim, "tex_wall_far", self._pick_texture(
            rng, self._real_far, lambda r, s: T.lab_backdrop(r, s), T.WALL_TEX))
        self._set_texture(sim, "tex_wall", self._pick_texture(
            rng, [], lambda r, s: T.lab_backdrop(r, s), T.WALL_TEX))

        ## materials: frame + arm brightness
        m.mat_rgba[:] = n["mat_rgba"]
        for name in ("mat_frame", "mat_strut"):
            mid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_MATERIAL, name)
            if mid >= 0:
                m.mat_rgba[mid, :3] = np.clip(n["mat_rgba"][mid, :3] * rng.uniform(1 - c["mat"], 1 + 2 * c["mat"]), 0, 1)
        m.geom_rgba[:] = n["geom_rgba"]
        arm_vis = [g for g in range(m.ngeom) if "__visual" in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "")]
        m.geom_rgba[arm_vis, :3] = np.clip(n["geom_rgba"][arm_vis, :3] * rng.uniform(1 - c["mat"] / 2, 1 + c["mat"]), 0, 1)

        ## lighting
        scale = rng.uniform(1 - c["light"], 1 + c["light"])
        tint = 1 + rng.normal(0, c["light_tint"], 3)
        m.light_diffuse[:] = np.clip(n["light_diffuse"] * scale * tint, 0, 2)
        m.light_pos[:] = n["light_pos"] + rng.normal(0, c["light_move"], n["light_pos"].shape) * [1, 1, 0.2]
        m.light_castshadow[:] = n["light_castshadow"]
        if c["light_move"]:
            m.light_castshadow[:] = rng.random(m.nlight) < 0.4
        m.vis.headlight.ambient[:] = np.clip(n["headlight"] * rng.uniform(1 - c["light"], 1 + c["light"]), 0, 1)

        ## cameras: pose + focal length
        m.cam_pos[:] = n["cam_pos"] + rng.normal(0, c["cam_pos"], n["cam_pos"].shape)
        for i in range(m.ncam):
            ax = rng.normal(size=3)
            ax /= np.linalg.norm(ax)
            dq = np.zeros(4)
            mujoco.mju_axisAngle2Quat(dq, ax, np.radians(rng.normal(0, c["cam_rot_deg"])))
            q = np.zeros(4)
            mujoco.mju_mulQuat(q, n["cam_quat"][i], dq)
            m.cam_quat[i] = q
        m.cam_intrinsic[:] = n["cam_intrinsic"]
        m.cam_intrinsic[:, :2] *= rng.normal(1, c["focal"], (m.ncam, 1))

        ## actuator around the fitted values
        p = copy.deepcopy(n["act_params"])
        if c["act"]:
            for j in p["joints"].values():
                for k in ("torque_scale", "armature", "frictionloss", "damping"):
                    j[k] = float(j[k] * np.exp(rng.normal(0, c["act"])))
            p["latency_s"] = float(max(0.0, p.get("latency_s", 0.008) + rng.normal(0, c["latency"])))
        from actuator import ServoBank
        goal = sim.servo.goal.copy()
        sim.act_params = p
        sim.servo = ServoBank(p)
        sim.servo.reset(goal, sim.t)          # keep holding where reset() put the arm
        for i, name in enumerate(sim.right_joints):
            jp = p["joints"][name.replace("right_", "")]
            da = sim.r_dadr[i]
            m.dof_armature[da] = jp["armature"]
            m.dof_frictionloss[da] = jp["frictionloss"]
            m.dof_damping[da] = jp["damping"]

        ## image pipeline, per episode
        self.episode = dict(
            gain=rng.normal(1, c["gain"]), gamma=np.exp(rng.normal(0, c["gamma"])),
            wb=1 + rng.normal(0, c["wb"], 3), noise=abs(rng.normal(0, c["noise"])),
            blur=rng.random() < c["blur"] * 0.5, jpeg=(int(rng.integers(55, 95)) if rng.random() < c["jpeg"] else None))

    def postprocess(self, cam: str, img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        e = self.episode
        if self.level == "none" or not e:
            return img
        import cv2
        ## gain, white balance and gamma are a per-channel map of 256 values:
        ## one table lookup instead of float maths on every pixel.  The old
        ## float64 version cost ~16 ms per 640x480 camera, which made `full`
        ## collection 19x slower than `none`.
        if "_lut" not in e:
            v = np.arange(256, dtype=np.float64)[:, None] / 255.0
            lut = np.clip(v * e["gain"] * np.asarray(e["wb"])[None, :], 0, 1) ** e["gamma"]
            e["_lut"] = np.round(lut * 255).astype(np.uint8).reshape(256, 1, 3)
        x = cv2.LUT(np.ascontiguousarray(img), e["_lut"])
        if e["noise"] > 0:
            n = rng.standard_normal(x.shape, dtype=np.float32) * np.float32(e["noise"])
            x = np.clip(x.astype(np.float32) + n, 0, 255).astype(np.uint8)
        if e["blur"]:
            x = cv2.GaussianBlur(x, (3, 3), 0)
        if e["jpeg"]:
            ok, buf = cv2.imencode(".jpg", x[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, e["jpeg"]])
            x = cv2.imdecode(buf, cv2.IMREAD_COLOR)[..., ::-1]
        return x

    def describe(self) -> Dict:
        return {"level": self.level, **{k: v for k, v in self.episode.items() if not k.startswith("_")}}


def main():
    import argparse
    import os
    from pathlib import Path
    import cv2
    os.environ.setdefault("MUJOCO_GL", "egl")
    from sim_env import GiavaSim
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", default="full", choices=list(LEVELS))
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--camera", default="top_scene")
    ap.add_argument("--task", choices=["none", "peg"], default="peg")
    args = ap.parse_args()
    task = None
    if args.task == "peg":
        from tasks.peg_insertion import PegInsertion
        task = PegInsertion()
    sim = GiavaSim(task=task, domain_rand=DomainRandomizer(args.level))
    tiles = []
    for i in range(args.n):
        obs = sim.reset(seed=i)
        tiles.append(cv2.resize(obs["images"][args.camera], (320, 240)))
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.concatenate([np.concatenate(tiles[r:r + 4], 1) for r in range(0, len(tiles), 4)], 0)
    out = Path(__file__).resolve().parent / "outputs" / f"dr_{args.level}_{args.camera}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
    print(out)


if __name__ == "__main__":
    main()
