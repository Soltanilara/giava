"""GiavaSim: the GIAVA tabletop in MuJoCo, with the real robot's interface.

The point of this class is that code written against it should not care
whether it is talking to the sim or the rig:

    action  (7,)  right arm absolute joint goal [rad] x6 + gripper MOTOR
                  angle (0.0 open, -1.5 closed) -- exactly the dataset's
                  `action` columns for the right arm
    step()  advances one control tick (50 Hz default).  The goal goes
            through the Dynamixel model (actuator.ServoBank): latency,
            velocity-capped profile, P-only loop, back-EMF motor
    obs     state / velocity / effort as joint_states reports them
            (4096-count quantised position, 0.229 rpm velocity units,
            master-motor current in mA), plus camera images with the real
            names and lens model, plus `privileged` ground truth that the
            real robot does not have (object poses, TCP pose, contacts).

Images
    render native (480x640, the real sensors) -> lens distortion -> resize
    to `image_size` -> domain-rand postprocess.  The same function serves
    live rollouts and `render_state()` (re-rendering a stored trajectory),
    so a training dataset and a policy evaluation see identical pixels.
    The per-frame image noise draws from its own generator seeded by
    (episode seed, tick, camera), not from `self.rng`: rendering a frame
    never changes what happens next, and re-rendering reproduces the live
    frame -- up to one grey level, which is how far two OpenGL contexts
    disagree on the same scene (selftest: replay_render_exact).

Quick look:
    python sim/sim_env.py                 # step a little, save camera PNGs
    python sim/sim_env.py --view          # interactive viewer, arm holds pose
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")

import _giava_paths  # noqa: F401
import mujoco

from actuator import ARM_JOINTS, GripperServo, ServoBank, load_params
import cameras as C

HERE = Path(__file__).resolve().parent

## Physical re-clock of the middle waist motor; see robot_control.py
## (MIDDLE_WAIST_RECLOCK_RAD).  Copied rather than imported because
## robot_control pulls in the ROS driver.
MIDDLE_WAIST_RECLOCK_RAD = -np.pi


def _wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def named_pose_urdf(arm: str, pose: str, reclock: float = MIDDLE_WAIST_RECLOCK_RAD) -> np.ndarray:
    """A named pose from arm_config.py, in URDF joint values.

    Left/right: driver == URDF.  Middle: the pose tables predate the
    2026-09-11 waist re-clock, so get_pose() adds `reclock` to the waist,
    and study_ik's driver->URDF adds (pi - reclock).  Net: waist + pi."""
    from arm_config import POSES
    q = np.asarray(POSES[arm][pose], float).copy()
    if arm == "middle":
        q[0] = _wrap(q[0] + reclock)                  # get_pose
        q[0] = _wrap(q[0] + (np.pi - reclock))        # driver_to_urdf
    return q


def middle_driver_to_urdf(q_driver, reclock: float = MIDDLE_WAIST_RECLOCK_RAD) -> np.ndarray:
    """Recorded middle-arm state -> URDF.  Pass reclock=0.0 for datasets
    recorded before 2026-09-11 (the motor had not been re-clocked)."""
    q = np.asarray(q_driver, float).copy()
    q[0] = _wrap(q[0] + (np.pi - reclock))
    return q


class GiavaSim:
    def __init__(self, spec=None, model=None, task=None, act_params: Optional[dict] = None,
                 camera_names: Sequence[str] = C.DEFAULT_SET, control_hz: float = 50.0,
                 distort: bool = True, render: bool = True, seed: int = 0,
                 domain_rand=None, image_size: Optional[Tuple[int, int]] = None):
        self.act_params = act_params or load_params()
        self.task = task
        if model is None:
            from build_scene import build_model
            spec, model = build_model(task=(task.add_to_spec if task else None),
                                      act_params=self.act_params,
                                      camera_names=camera_names, verbose=False)
        self.spec, self.model = spec, model
        self.data = mujoco.MjData(model)
        self.rng = np.random.default_rng(seed)
        self.control_dt = 1.0 / control_hz
        self.n_sub = max(1, int(round(self.control_dt / model.opt.timestep)))
        self.dr = domain_rand

        m = model
        jid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
        aid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, n)
        self.right_joints = [f"right_{j}" for j in ARM_JOINTS]
        self.r_qadr = np.array([m.jnt_qposadr[jid(n)] for n in self.right_joints])
        self.r_dadr = np.array([m.jnt_dofadr[jid(n)] for n in self.right_joints])
        self.r_act = np.array([aid(n) for n in self.right_joints])
        self.f_qadr = m.jnt_qposadr[jid("right_left_finger")]
        self.f_dadr = m.jnt_dofadr[jid("right_left_finger")]
        self.f2_qadr = m.jnt_qposadr[jid("right_right_finger")]
        self.f_act = aid("right_gripper")
        self.tcp_site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "right_tcp")

        from build_scene import ARM_JOINT_NAMES
        self.held = {}
        for arm in ("left", "middle"):
            names = [n for n in ARM_JOINT_NAMES[arm] if aid(n) >= 0]
            self.held[arm] = (np.array([m.jnt_qposadr[jid(n)] for n in names]),
                              np.array([aid(n) for n in names]))
        self.left_fingers = [(m.jnt_qposadr[jid(f)], aid(f))
                             for f in ("left_left_finger", "left_right_finger") if aid(f) >= 0]

        self.servo = ServoBank(self.act_params)
        self.gripper = GripperServo(self.act_params)

        self.camera_names = [n for n in camera_names
                             if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, n) >= 0]
        self.cams = C.resolve_cameras(self.camera_names, verbose=False)
        self._renderer = None
        self._render_enabled = render
        self._distorters = ({n: C.Distorter(self.cams[n]) for n in self.camera_names}
                            if distort and render else {})
        ## (height, width) of the images handed out; None = native 480x640
        self.image_size = tuple(image_size) if image_size else None
        ## which cameras observe() renders (None = all of camera_names).  The
        ## model always carries every camera so that reset(seed) draws the
        ## same domain randomisation whatever subset is being looked at.
        self.render_names: Optional[Sequence[str]] = None
        self.t = 0.0
        self.tick = 0                    # control ticks since reset() returned
        self.episode_seed = seed
        ## a known mass held in the gripper (sysid payload test), applied as
        ## its weight at the TCP; set before reset/step
        self.payload_kg = 0.0
        self._gb_body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "right_gripper_base")

    # ------------------------------------------------------------------ #
    # setup
    # ------------------------------------------------------------------ #
    def set_held_pose(self, arm: str, q_urdf):
        qadr, act = self.held[arm]
        q = np.asarray(q_urdf, float)[: len(qadr)]
        self.data.qpos[qadr] = q
        self.data.ctrl[act] = q
        if arm == "left":
            for qa, a in self.left_fingers:
                self.data.qpos[qa] = 0.02
                self.data.ctrl[a] = 0.02

    def set_right(self, q, gripper_angle: float = 0.0):
        """Teleport the right arm (and reset the servo state to hold there)."""
        q = np.asarray(q, float)
        self.data.qpos[self.r_qadr] = q
        self.data.qvel[self.r_dadr] = 0
        f = float(np.clip(GripperServo.angle_to_finger(gripper_angle),
                          *self.model.jnt_range[mujoco.mj_name2id(
                              self.model, mujoco.mjtObj.mjOBJ_JOINT, "right_left_finger")]))
        self.data.qpos[self.f_qadr] = f
        self.data.qpos[self.f2_qadr] = f
        self.servo.reset(q, self.t)
        self.gripper.set_goal(gripper_angle)

    def reset(self, q_right=None, gripper_angle: float = 0.0, seed: Optional[int] = None,
              held_poses: Optional[Dict[str, str]] = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
            self.episode_seed = int(seed)
        mujoco.mj_resetData(self.model, self.data)
        self.t = 0.0
        from build_scene import load_scene_cfg
        poses = dict(load_scene_cfg()["arm_poses"])
        poses.pop("_note", None)
        if held_poses:
            poses.update(held_poses)
        for arm in ("left", "middle"):
            self.set_held_pose(arm, named_pose_urdf(arm, poses[arm]))
        if q_right is None:
            q_right = named_pose_urdf("right", poses["right"])
        self.set_right(q_right, gripper_angle)
        if self.task is not None:
            self.task.reset(self, self.rng)
        if self.dr is not None:
            self.dr.on_reset(self, self.rng)
        mujoco.mj_forward(self.model, self.data)
        ## let contacts and the servo droop settle before the first frame
        self._settle(0.5)
        return self.observe()

    def _settle(self, seconds: float):
        hold = self.servo.goal.copy()
        g = GripperServo.finger_to_angle(self.gripper.goal_m)
        for _ in range(int(seconds / self.control_dt)):
            self.step(np.concatenate([hold, [g]]), render=False)
        self.t = 0.0
        self.tick = 0
        self.servo._t_ctrl = 0.0
        self.servo.pending.clear()

    # ------------------------------------------------------------------ #
    # stepping
    # ------------------------------------------------------------------ #
    def step(self, action, render: bool = True, duration: Optional[float] = None):
        """One control tick.  `duration` overrides the tick length (replaying
        real logs with their actual command intervals)."""
        action = np.asarray(action, float)
        n_sub = self.n_sub if duration is None else max(1, int(round(duration / self.model.opt.timestep)))
        self.servo.set_goal(action[:6], self.t)
        self.gripper.set_goal(action[6])
        m, d = self.model, self.data
        dt = m.opt.timestep
        for _ in range(n_sub):
            q = d.qpos[self.r_qadr]
            qd = d.qvel[self.r_dadr]
            d.ctrl[self.r_act] = self.servo.torque(q, qd, self.t + dt, dt)
            d.ctrl[self.f_act] = self.gripper.force(d.qpos[self.f_qadr], d.qvel[self.f_dadr])
            if self.payload_kg:
                d.qfrc_applied[:] = 0
                mujoco.mj_applyFT(m, d, np.array([0, 0, -9.81 * self.payload_kg]), np.zeros(3),
                                  d.site_xpos[self.tcp_site], self._gb_body, d.qfrc_applied)
            mujoco.mj_step(m, d)
            self.t += dt
        ## mj_step leaves xpos / contacts from the START of its last substep,
        ## one timestep behind qpos.  Recompute the position-dependent
        ## quantities so that observations, privileged state and images all
        ## describe the same instant -- the instant render_state() reproduces
        ## from the stored qpos.  fwdPosition does not run the constraint
        ## solver, so it leaves the dynamics (warmstart included) untouched.
        mujoco.mj_fwdPosition(m, d)
        self.tick += 1
        if self.task is not None and hasattr(self.task, "after_step"):
            self.task.after_step(self)
        return self.observe(render=render)

    def observe(self, render: bool = True) -> dict:
        d = self.data
        q = d.qpos[self.r_qadr].copy()
        qd = d.qvel[self.r_dadr].copy()
        pos, vel, cur = self.servo.observe(q, qd)
        f = d.qpos[self.f_qadr]
        g_angle = float(GripperServo.finger_to_angle(f))
        g_force = self.gripper.force(f, d.qvel[self.f_dadr])
        g_cur = g_force / max(self.gripper.force_max, 1e-9) * self.act_params["gripper"]["current_limit_ma"]
        obs = {
            "time": self.t,
            "state": np.concatenate([pos, [g_angle]]).astype(np.float32),
            "velocity": np.concatenate([vel, [0.0]]).astype(np.float32),
            "effort": np.concatenate([cur, [g_cur]]).astype(np.float32),
            "privileged": self.privileged(),
        }
        if render and self._render_enabled:
            obs["images"] = self.render(self.render_names)
        return obs

    def privileged(self) -> dict:
        d = self.data
        out = {
            "q_true": d.qpos[self.r_qadr].copy(),
            "qd_true": d.qvel[self.r_dadr].copy(),
            "finger_m": float(d.qpos[self.f_qadr]),
            "tcp_pos": d.site_xpos[self.tcp_site].copy(),
            "tcp_mat": d.site_xmat[self.tcp_site].reshape(3, 3).copy(),
            "servo_goal": self.servo.goal.copy(),
            "profile_pos": self.servo.p_des.copy(),
        }
        if self.task is not None:
            out.update(self.task.privileged(self))
        return out

    # ------------------------------------------------------------------ #
    # rendering
    # ------------------------------------------------------------------ #
    @property
    def renderer(self):
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, 480, 640)
        return self._renderer

    def render(self, names: Optional[Sequence[str]] = None, distort: bool = True) -> Dict[str, np.ndarray]:
        out = {}
        r = self.renderer
        for n in names or self.camera_names:
            r.update_scene(self.data, camera=n)
            img = r.render()
            if distort and n in self._distorters:
                img = self._distorters[n](img)
            if self.image_size and img.shape[:2] != self.image_size:
                import cv2
                img = cv2.resize(img, (self.image_size[1], self.image_size[0]), interpolation=cv2.INTER_AREA)
            if self.dr is not None:
                img = self.dr.postprocess(n, img, self._image_rng(n))
            out[n] = img
        return out

    def _image_rng(self, cam: str) -> np.random.Generator:
        """Noise for this (episode, tick, camera) and nothing else."""
        c = self.camera_names.index(cam) if cam in self.camera_names else 99
        return np.random.default_rng([self.episode_seed, self.tick, c, 0x1AA6E])

    def set_state(self, qpos, qvel=None):
        """Put the scene at a stored state (positions only matter for images)."""
        self.data.qpos[:] = qpos
        self.data.qvel[:] = 0 if qvel is None else qvel
        mujoco.mj_fwdPosition(self.model, self.data)

    def render_state(self, qpos, tick: int, names: Optional[Sequence[str]] = None) -> Dict[str, np.ndarray]:
        """Images of a stored trajectory frame.  Call after reset(seed) with
        the episode's seed, so the model (block pose, domain-rand textures,
        lights, cameras) is the one the trajectory was recorded in."""
        self.set_state(qpos)
        self.tick = int(tick)
        return self.render(names)

    def fingerprint(self) -> str:
        """Hash of every model field reset() randomises.  Stored with each
        trajectory; replay refuses to render if it differs, which catches a
        changed task, domain-rand or scene between generating and rendering."""
        import hashlib
        m = self.model
        h = hashlib.sha1()
        for a in (m.body_pos, m.body_quat, m.cam_pos, m.cam_quat, m.cam_intrinsic, m.light_pos,
                  m.light_diffuse, m.mat_rgba, m.geom_rgba, m.tex_data, m.dof_armature, m.dof_damping):
            h.update(np.ascontiguousarray(a).tobytes())
        return h.hexdigest()[:16]

    def render_free(self, cam_name="overview", w=960, h=720):
        r = mujoco.Renderer(self.model, h, w)
        r.update_scene(self.data, camera=cam_name)
        img = r.render()
        r.close()
        return img

    def save_camera_grid(self, out_dir: Path) -> Path:
        import cv2
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        imgs = self.render()
        tiles = []
        for n, img in imgs.items():
            cv2.imwrite(str(out_dir / f"{n}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            t = img.copy()
            cv2.putText(t, n, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            tiles.append(t)
        ov = self.render_free()
        cv2.imwrite(str(out_dir / "overview.png"), cv2.cvtColor(ov, cv2.COLOR_RGB2BGR))
        while len(tiles) % 3:
            tiles.append(np.zeros_like(tiles[0]))
        rows = [np.concatenate(tiles[i:i + 3], 1) for i in range(0, len(tiles), 3)]
        grid = np.concatenate(rows, 0)
        p = out_dir / "grid.png"
        cv2.imwrite(str(p), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
        return p

    def launch_viewer(self):
        """Passive viewer; the right arm holds its current goal.  Needs a display
        (unset MUJOCO_GL=egl)."""
        import time
        import mujoco.viewer
        hold = np.concatenate([self.servo.goal, [GripperServo.finger_to_angle(self.gripper.goal_m)]])
        with mujoco.viewer.launch_passive(self.model, self.data) as v:
            while v.is_running():
                t0 = time.time()
                self.step(hold, render=False)
                v.sync()
                time.sleep(max(0.0, self.control_dt - (time.time() - t0)))

    def close(self):
        if self._renderer is not None:
            try:
                self._renderer.close()
            except Exception:
                pass
            self._renderer = None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--view", action="store_true")
    ap.add_argument("--task", choices=["none", "peg"], default="none")
    ap.add_argument("--out", default=str(HERE / "generated" / "preview"))
    args = ap.parse_args()
    if args.view and os.environ.get("MUJOCO_GL") == "egl":
        raise SystemExit("the viewer needs a display: MUJOCO_GL=glfw python sim/sim_env.py --view")
    task = None
    if args.task == "peg":
        from tasks.peg_insertion import PegInsertion
        task = PegInsertion()
    sim = GiavaSim(task=task)
    obs = sim.reset(seed=0)
    print("state", np.round(obs["state"], 3), "effort mA", np.round(obs["effort"], 0))
    print("tcp", np.round(obs["privileged"]["tcp_pos"], 3))
    if args.view:
        sim.launch_viewer()
    else:
        print("wrote", sim.save_camera_grid(Path(args.out)))
    sim.close()


if __name__ == "__main__":
    main()
