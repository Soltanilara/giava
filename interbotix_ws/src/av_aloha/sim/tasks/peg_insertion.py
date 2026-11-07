"""Peg insertion: pick an upright square peg anywhere on the table and insert
it into a square hole in a block placed anywhere on the table.

Chosen with Ian (2026-10-15): one peg, one hole, only the initial poses are
randomised; small clearance so success needs precision and the policy's
drift out of distribution shows up as misses.

GEOMETRY (params below, all metres; print the real parts from the same numbers)
    peg     square section `peg_side`, height `peg_height`, stands upright
    block   `block_side` square, `block_height` tall, a square hole of
            peg_side + clearance through the top, `hole_depth` deep
    clearance 2 mm default (1 mm = hard, 4 mm = easy)

The block is STATIC (welded where reset puts it): a heavy printed block on
butcher block does not slide under a light peg, and a static body cannot
explode.  `free_block=True` makes it a free body if that matters.

WHAT IT PROVIDES TO THE ENV
    add_to_spec(spec)      bodies, geoms, sites
    reset(sim, rng)        random poses inside the right arm's reach
    privileged(sim)        peg/hole poses, relative pose, contacts, stage facts
    success(sim)           inserted at least `success_depth`
    labels(sim, phase)     dense per-frame annotation (labels.py)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np

import mujoco

WORLD_BIT, ACTIVE_BIT, HELD_BIT = 1, 2, 4
OBJ_AFFINITY = WORLD_BIT | ACTIVE_BIT | HELD_BIT

RIGHT_BASE_XY = np.array([-0.52, -0.019])


def _yaw_quat(yaw):
    return np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])


def _quat_yaw(q):
    w, x, y, z = q
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


@dataclass
class PegInsertion:
    peg_side: float = 0.020
    peg_height: float = 0.070
    peg_mass: float = 0.030
    clearance: float = 0.002
    block_side: float = 0.080
    block_height: float = 0.040
    hole_depth: float = 0.035
    success_depth: float = 0.020
    friction: float = 0.8
    free_block: bool = False
    ## spawn region: inside the inner frame, within the right arm's reach
    x_range: tuple = (-0.36, -0.03)
    y_range: tuple = (-0.30, 0.20)
    reach: tuple = (0.18, 0.46)
    min_separation: float = 0.13
    yaw_range: float = np.pi / 4
    peg_color: tuple = (0.85, 0.15, 0.12, 1.0)
    block_color: tuple = (0.15, 0.35, 0.85, 1.0)
    instruction: str = "pick up the red peg and insert it into the hole in the blue block"

    # ------------------------------------------------------------------ #
    def add_to_spec(self, spec: mujoco.MjSpec):
        w = spec.worldbody
        mat_peg = spec.add_material(name="mat_peg")
        mat_peg.rgba = list(self.peg_color)
        mat_blk = spec.add_material(name="mat_block")
        mat_blk.rgba = list(self.block_color)

        peg = w.add_body(name="peg", pos=[-0.2, -0.1, self.peg_height / 2])
        peg.add_freejoint(name="peg_free")
        peg.add_geom(name="peg", type=mujoco.mjtGeom.mjGEOM_BOX,
                     size=[self.peg_side / 2, self.peg_side / 2, self.peg_height / 2],
                     mass=self.peg_mass, material="mat_peg", friction=[self.friction, 0.01, 0.001],
                     contype=WORLD_BIT, conaffinity=OBJ_AFFINITY, condim=4,
                     solref=[0.004, 1.0], solimp=[0.95, 0.99, 0.001, 0.5, 2])
        peg.add_site(name="peg_bottom", pos=[0, 0, -self.peg_height / 2], size=[0.003, 0, 0])
        peg.add_site(name="peg_top", pos=[0, 0, self.peg_height / 2], size=[0.003, 0, 0])

        blk = w.add_body(name="block", pos=[-0.2, 0.1, 0.0])
        if self.free_block:
            blk.add_freejoint(name="block_free")
        hw = (self.peg_side + self.clearance) / 2           # hole half width
        bw = self.block_side / 2
        wall = (bw - hw) / 2
        H = self.block_height
        floor_t = H - self.hole_depth
        kw = dict(type=mujoco.mjtGeom.mjGEOM_BOX, material="mat_block",
                  friction=[self.friction, 0.01, 0.001], contype=WORLD_BIT,
                  conaffinity=OBJ_AFFINITY, condim=4, solref=[0.004, 1.0])
        if self.free_block:
            kw["density"] = 1250
        blk.add_geom(name="block_floor", pos=[0, 0, floor_t / 2], size=[bw, bw, floor_t / 2], **kw)
        zc, zh = floor_t + self.hole_depth / 2, self.hole_depth / 2
        blk.add_geom(name="block_wall_px", pos=[hw + wall, 0, zc], size=[wall, bw, zh], **kw)
        blk.add_geom(name="block_wall_nx", pos=[-hw - wall, 0, zc], size=[wall, bw, zh], **kw)
        blk.add_geom(name="block_wall_py", pos=[0, hw + wall, zc], size=[hw, wall, zh], **kw)
        blk.add_geom(name="block_wall_ny", pos=[0, -hw - wall, zc], size=[hw, wall, zh], **kw)
        blk.add_site(name="hole_top", pos=[0, 0, H], size=[0.003, 0, 0])
        blk.add_site(name="hole_bottom", pos=[0, 0, floor_t], size=[0.003, 0, 0])

    # ------------------------------------------------------------------ #
    def _ids(self, m):
        if not hasattr(self, "_cache") or self._cache[0] is not m:
            g = lambda t, n: mujoco.mj_name2id(m, t, n)
            O = mujoco.mjtObj
            peg_j = g(O.mjOBJ_JOINT, "peg_free")
            self._cache = (m, dict(
                peg_body=g(O.mjOBJ_BODY, "peg"), block_body=g(O.mjOBJ_BODY, "block"),
                peg_qadr=m.jnt_qposadr[peg_j], peg_dadr=m.jnt_dofadr[peg_j],
                peg_geom=g(O.mjOBJ_GEOM, "peg"),
                block_geoms={g(O.mjOBJ_GEOM, n) for n in ("block_floor", "block_wall_px", "block_wall_nx",
                                                          "block_wall_py", "block_wall_ny")},
                finger_geoms={i for i in range(m.ngeom)
                              if "right_" in (mujoco.mj_id2name(m, O.mjOBJ_GEOM, i) or "")
                              and "finger" in (mujoco.mj_id2name(m, O.mjOBJ_GEOM, i) or "")
                              and "__collision" in (mujoco.mj_id2name(m, O.mjOBJ_GEOM, i) or "")},
                table_geom=g(O.mjOBJ_GEOM, "table"),
                hole_top=g(O.mjOBJ_SITE, "hole_top"), peg_bottom=g(O.mjOBJ_SITE, "peg_bottom"),
                peg_top=g(O.mjOBJ_SITE, "peg_top")))
        return self._cache[1]

    def sample_poses(self, rng):
        for _ in range(1000):
            xy = np.array([rng.uniform(*self.x_range), rng.uniform(*self.y_range)])
            xy2 = np.array([rng.uniform(*self.x_range), rng.uniform(*self.y_range)])
            ok = all(self.reach[0] <= np.linalg.norm(p - RIGHT_BASE_XY) <= self.reach[1] for p in (xy, xy2))
            if ok and np.linalg.norm(xy - xy2) >= self.min_separation:
                return (xy, rng.uniform(-self.yaw_range, self.yaw_range),
                        xy2, rng.uniform(-self.yaw_range, self.yaw_range))
        raise RuntimeError("could not sample peg/block poses; check the ranges")

    def reset(self, sim, rng, poses=None):
        m, d = sim.model, sim.data
        ids = self._ids(m)
        peg_xy, peg_yaw, blk_xy, blk_yaw = poses or self.sample_poses(rng)
        a = ids["peg_qadr"]
        d.qpos[a:a + 3] = [peg_xy[0], peg_xy[1], self.peg_height / 2 + 0.0005]
        d.qpos[a + 3:a + 7] = _yaw_quat(peg_yaw)
        d.qvel[ids["peg_dadr"]:ids["peg_dadr"] + 6] = 0
        b = ids["block_body"]
        if self.free_block:
            j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "block_free")
            qa = m.jnt_qposadr[j]
            d.qpos[qa:qa + 3] = [blk_xy[0], blk_xy[1], 0.0005]
            d.qpos[qa + 3:qa + 7] = _yaw_quat(blk_yaw)
        else:
            m.body_pos[b] = [blk_xy[0], blk_xy[1], 0.0]
            m.body_quat[b] = _yaw_quat(blk_yaw)
        self.last_poses = (np.asarray(peg_xy), float(peg_yaw), np.asarray(blk_xy), float(blk_yaw))
        self._grasp_rel = None

    # ------------------------------------------------------------------ #
    def privileged(self, sim) -> Dict:
        m, d = sim.model, sim.data
        ids = self._ids(m)
        peg_pos = d.xpos[ids["peg_body"]].copy()
        peg_quat = d.xquat[ids["peg_body"]].copy()
        hole_top = d.site_xpos[ids["hole_top"]].copy()
        blk_quat = d.xquat[ids["block_body"]].copy()
        peg_bot = d.site_xpos[ids["peg_bottom"]].copy()
        finger_contact = peg_block = peg_table = 0
        for i in range(d.ncon):
            c = d.contact[i]
            pair = {c.geom1, c.geom2}
            if ids["peg_geom"] in pair:
                other = (pair - {ids["peg_geom"]}).pop() if len(pair) == 2 else -1
                if other in ids["finger_geoms"]:
                    finger_contact += 1
                elif other in ids["block_geoms"]:
                    peg_block += 1
                elif other == ids["table_geom"]:
                    peg_table += 1
        tilt = np.degrees(np.arccos(np.clip(d.xmat[ids["peg_body"]].reshape(3, 3)[2, 2], -1, 1)))
        depth = float(hole_top[2] - peg_bot[2])
        xy_err = (peg_bot - hole_top)[:2]
        return {
            "peg_pos": peg_pos, "peg_quat": peg_quat, "peg_yaw": float(_quat_yaw(peg_quat)),
            "peg_tilt_deg": float(tilt), "hole_pos": hole_top, "hole_yaw": float(_quat_yaw(blk_quat)),
            "peg_bottom": peg_bot, "insert_depth_m": depth, "peg_hole_xy_m": xy_err,
            "finger_peg_contacts": finger_contact, "peg_block_contacts": peg_block,
            "peg_table_contacts": peg_table,
            "grasped": bool(finger_contact >= 2 and peg_bot[2] > 0.004),
            "success": bool(depth >= self.success_depth and np.linalg.norm(xy_err) < self.clearance + 0.004),
            ## lying on its side: the scripted grasp assumes an upright peg,
            ## so nothing scripted can recover this
            "peg_fallen": bool(tilt > 45.0 and finger_contact < 2),
        }

    def success(self, sim) -> bool:
        return self.privileged(sim)["success"]

    def env_state(self, sim) -> np.ndarray:
        """Privileged object state for observation.environment_state:
        peg xyz + yaw(cos, sin) + tilt, hole xyz + yaw(cos, sin)  -> 11"""
        p = self.privileged(sim)
        return np.array([*p["peg_pos"], np.cos(4 * p["peg_yaw"]), np.sin(4 * p["peg_yaw"]),
                         np.radians(p["peg_tilt_deg"]), *p["hole_pos"],
                         np.cos(4 * p["hole_yaw"]), np.sin(4 * p["hole_yaw"])], np.float32)

    ENV_STATE_NAMES = ["peg_x", "peg_y", "peg_z", "peg_cos4yaw", "peg_sin4yaw", "peg_tilt",
                       "hole_x", "hole_y", "hole_z", "hole_cos4yaw", "hole_sin4yaw"]


## The task as a funnel.  Each stage implies the ones before it was reached
## at some point, so "where do episodes die" is a row of counts.  Used by
## eval_policy.py (per-episode first_tick of each stage) and by the
## intervention supervisor (no stage progress for a while = stalled).
STAGES = ("grasped", "lifted", "over_hole", "entered", "success")


class StageTracker:
    def __init__(self, task: PegInsertion):
        self.task = task
        self.reset()

    def reset(self):
        self.first_tick: Dict[str, Optional[int]] = {s: None for s in STAGES}
        self.success_streak = 0

    def update(self, p: Dict, tick: int) -> str:
        """Record this tick's privileged state; returns the furthest stage
        reached so far ('none' before the first)."""
        xy = float(np.linalg.norm(p["peg_hole_xy_m"]))
        above = float(p["peg_bottom"][2] - p["hole_pos"][2])
        now = {
            "grasped": p["grasped"],
            "lifted": p["grasped"] and p["peg_bottom"][2] > 0.03,
            "over_hole": p["grasped"] and xy < 0.01 and -0.002 < above < 0.03,
            "entered": p["insert_depth_m"] > 0.003 and xy < self.task.clearance + 0.004,
            "success": p["success"],
        }
        for s in STAGES:
            if now[s] and self.first_tick[s] is None:
                self.first_tick[s] = tick
        self.success_streak = self.success_streak + 1 if p["success"] else 0
        return self.furthest()

    def furthest(self) -> str:
        reached = [s for s in STAGES if self.first_tick[s] is not None]
        return reached[-1] if reached else "none"
