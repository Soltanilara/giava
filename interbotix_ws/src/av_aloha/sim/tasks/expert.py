"""Scripted peg-insertion expert for GiavaSim, with recovery behaviours.

It drives the arm through the SAME interface a policy uses -- absolute joint
goals + gripper motor angle at 50 Hz through the servo model -- so its
demonstrations carry the real droop, lag and profile limits.

How it moves
------------
Cartesian TCP waypoints, minimum-jerk between them, damped-least-squares
IK on the sim model each tick.  A slow integral on (target TCP - actual
TCP) cancels servo droop the way an operator corrects by eye; without it
the open-loop IK target ends ~1-3 cm low.

Phases:  approach -> descend -> grasp -> lift -> transport -> align ->
         insert -> release -> retreat
Recovery (each one is labelled, so it is usable as correction data):
  regrasp  the peg is not in the fingers after `grasp`/`lift`, or it falls
           during transport: go back above where it now is and redo it
  retry    the peg hits the block top without entering the hole: lift
           1.5 cm, re-centre on the hole using the measured peg position,
           and descend again (up to `max_retries`)

Style randomisation (per episode) keeps demonstrations from being identical:
speed, hover heights, a lateral approach offset, grasp height, and how
long the gripper waits after closing.  `style="clean"` turns it off.

Two things exist for the data-collection study (sim/generate.py):
  takeover(obs, action)   start from WHATEVER state a policy left the scene
                          in -- the intervener for policy rollouts
  perturber               a tasks.perturb.Perturber that pushes the arm off
                          its path for a moment (DART).  `act()` still
                          returns what the expert WANTS (the label);
                          `self.executed` is what was actually sent.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

import mujoco
from scipy.spatial.transform import Rotation as Rot

GRIPPER_OPEN, GRIPPER_CLOSED = 0.0, -1.5


def _min_jerk(s):
    s = np.clip(s, 0.0, 1.0)
    return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5


def _R_down(yaw):
    """Gripper pointing down (+z of gripper_base = -z world), fingers
    separating along world (cos yaw, sin yaw, 0)."""
    x = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    z = np.array([0.0, 0.0, -1.0])
    y = np.cross(z, x)
    return np.stack([x, y, z], 1)


def _wrap_quarter(a):
    return (a + np.pi / 4) % (np.pi / 2) - np.pi / 4


class IK:
    """Damped least squares on the right arm, TCP site position + orientation."""

    def __init__(self, sim):
        self.m = sim.model
        self.d = mujoco.MjData(sim.model)
        self.qadr, self.dadr = sim.r_qadr, sim.r_dadr
        self.site = sim.tcp_site
        jids = [mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in sim.right_joints]
        self.lo = self.m.jnt_range[jids, 0] + 0.02
        self.hi = self.m.jnt_range[jids, 1] - 0.02

    def fk(self, q):
        self.d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)        # mj_jacSite needs cdof; zeros otherwise
        return self.d.site_xpos[self.site].copy(), self.d.site_xmat[self.site].reshape(3, 3).copy()

    def solve(self, q0, p_t, R_t, iters=60, damping=1e-3, w_rot=0.3):
        q = np.asarray(q0, float).copy()
        jp = np.zeros((3, self.m.nv))
        jr = np.zeros((3, self.m.nv))
        err = np.inf
        for _ in range(iters):
            p, R = self.fk(q)
            e_p = p_t - p
            Re = R_t @ R.T
            e_r = 0.5 * np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]])
            e = np.concatenate([e_p, w_rot * e_r])
            err = float(np.linalg.norm(e_p))
            if err < 2e-4 and np.linalg.norm(e_r) < 2e-3:
                break
            mujoco.mj_jacSite(self.m, self.d, jp, jr, self.site)
            J = np.concatenate([jp[:, self.dadr], w_rot * jr[:, self.dadr]])
            dq = J.T @ np.linalg.solve(J @ J.T + damping * np.eye(6), e)
            q = np.clip(q + np.clip(dq, -0.2, 0.2), self.lo, self.hi)
        return q, err


@dataclass
class Style:
    speed: float = 0.12            # m/s, cruise
    hover: float = 0.08            # m above the peg top before descending
    grasp_below_top: float = 0.022 # TCP this far below the peg top
    approach_offset: tuple = (0.0, 0.0)
    close_wait: float = 0.5        # s after closing before lifting
    insert_speed: float = 0.03     # m/s while inserting

    @classmethod
    def sample(cls, rng):
        return cls(speed=rng.uniform(0.08, 0.18), hover=rng.uniform(0.05, 0.11),
                   grasp_below_top=rng.uniform(0.016, 0.026),
                   approach_offset=tuple(rng.normal(0, 0.015, 2)),
                   close_wait=rng.uniform(0.35, 0.8), insert_speed=rng.uniform(0.02, 0.045))


class PegExpert:
    def __init__(self, sim, task, rng=None, style: str = "random", max_retries: int = 3,
                 perturber=None):
        self.sim, self.task = sim, task
        self.rng = rng or np.random.default_rng(0)
        self.ik = IK(sim)
        self.style = Style.sample(self.rng) if style == "random" else Style()
        self.max_retries = max_retries
        self.perturber = perturber
        self.reset()

    # ------------------------------------------------------------------ #
    def reset(self):
        s = self.sim
        self.q_cmd = s.privileged()["q_true"].copy()
        p, R = self.ik.fk(self.q_cmd)
        self.tcp_target = p
        self.R_target = R
        self.correction = np.zeros(3)
        self.gripper = GRIPPER_OPEN
        self.executed = np.concatenate([self.q_cmd, [self.gripper]])
        self.perturbed = False
        self.plan: List[Dict] = []
        self.phase = "start"
        self.retries = 0
        self.regrasps = 0
        self.done = False
        self.events: List[str] = []
        self._segment = None
        self._t = 0.0
        self.grasp_yaw = None
        self.hold = None             # measured TCP -> peg-bottom height once grasped
        if self.perturber is not None:
            self.perturber.reset()
        self._replan("approach")

    def takeover(self, obs, action) -> None:
        """Take control from wherever the scene is now.

        `action` is the last command the arm was sent (7,), so the expert's
        first command continues from it instead of jumping.  Decides what is
        left to do from the privileged state:
          peg fallen over            -> done, event 'unrecoverable'
          already inserted           -> release and retreat
          peg in hand, jammed/partly in the hole -> retry
          peg in hand                -> transport, align, insert
          otherwise                  -> clear upward, then regrasp
        """
        action = np.asarray(action, float)
        P = obs["privileged"]
        self.q_cmd = action[:6].copy()
        self.tcp_target, self.R_target = self.ik.fk(self.q_cmd)
        self.correction = np.zeros(3)
        self.gripper = float(action[6])
        self.executed = action.copy()
        self.plan, self._segment, self._t = [], None, 0.0
        self.done = False
        self.events.append("takeover")
        R_now = P["tcp_mat"]
        if P.get("peg_fallen"):
            self.events.append("unrecoverable")
            self.done, self.phase = True, "done"
            return
        if P["grasped"]:
            self.grasp_yaw = float(np.arctan2(R_now[1, 0], R_now[0, 0]))
            self.hold = float(P["tcp_pos"][2] - P["peg_bottom"][2])
        if P["success"]:
            hole = P["hole_pos"]
            here = self.tcp_target
            self._seg("release", here, gripper=GRIPPER_OPEN, wait=0.4)
            self._seg("retreat", [here[0], here[1], hole[2] + self._hold() + 0.08], speed=self.style.speed * 0.8)
        elif (P["grasped"] and np.linalg.norm(P["peg_hole_xy_m"]) < 0.015
              and (P["peg_block_contacts"] > 0 or P["insert_depth_m"] > -0.015)):
            ## near the hole top (covers the supervisor's whole 12 mm
            ## "misaligned" window): lift a little, re-centre, insert.
            ## insert_depth is hole-top height minus peg-bottom height, so it
            ## only means "in the hole" when the peg is over the hole
            self._replan("retry")
        elif P["grasped"]:
            self._replan("transport")
        else:
            peg_top = P["peg_pos"][2] + self.task.peg_height / 2
            z_safe = max(self.tcp_target[2], peg_top + self.style.hover,
                         P["hole_pos"][2] + self.style.hover)
            self.gripper = GRIPPER_OPEN
            self._seg("clear", [self.tcp_target[0], self.tcp_target[1], z_safe], gripper=GRIPPER_OPEN,
                      speed=0.08, min_t=0.3)
            self._replan("regrasp", keep_plan=True)

    # ------------------------------------------------------------------ #
    def _peg(self):
        return self.task.privileged(self.sim)

    def _hold(self):
        """TCP height above the peg's bottom while holding it: measured once
        grasped (so a re-grasp or a takeover plans with the real grip), the
        planned value before that."""
        return self.hold if self.hold is not None else self.task.peg_height - self.style.grasp_below_top

    def _path_ik(self, where, R_goal, steps=10):
        """Joint angles at the end of a straight move from the current
        command to (`where`, R_goal), solved the way act() solves it: in
        small steps, each seeded by the last.  Returns (q, position error,
        smallest wrist_rotate clearance from its limits along the way).

        Why not one IK solve at the goal: the arm has several joint
        solutions for one gripper pose, and a solve seeded far away can land
        on a different one than the arm actually reaches by moving there.
        A one-shot solve rated a grasp yaw "wrist_rotate at -0.4, safe"
        when the real descent drove wrist_rotate into its 3.12 limit, the
        gripper stopped 13 deg short, and the peg twisted in the grasp
        (seed 15 of the 2026-11-02 pools)."""
        q = self.q_cmd.copy()
        p0, R0 = self.ik.fk(q)
        dR = Rot.from_matrix(R_goal @ R0.T).as_rotvec()
        margin = np.inf
        err = np.inf
        for i in range(1, steps + 1):
            s = i / steps
            q, err = self.ik.solve(q, p0 + s * (np.asarray(where) - p0),
                                   Rot.from_rotvec(s * dR).as_matrix() @ R0, iters=30)
            margin = min(margin, q[5] - self.ik.lo[5], self.ik.hi[5] - q[5])
        return q, err, margin

    def _choose_yaw(self, base_yaw, where, near_yaw=None):
        """One of the four gripper yaws a square peg allows (base + k*90
        deg), among those the arm reaches AT `where` -- moving there from
        where it is now (_path_ik) -- with wrist_rotate kept 0.3 rad clear
        of its limits all the way:
          near_yaw None   the one with wrist_rotate closest to zero (grasp)
          near_yaw given  the one closest to near_yaw (transport: turning
                          the wrist 90 deg with the peg in hand makes it
                          slip in the fingers, so turn as little as possible)

        History: the grasp yaw used to be rated by IK at the arm's START
        pose.  For seed 455 that left wrist_rotate at 2.83 rad at the peg;
        carrying it to a hole on the other side needed ~3.5 rad, past the
        3.12 limit, and the peg arrived 26 deg off the hole."""
        best = None
        for k in range(4):
            yaw = base_yaw + k * np.pi / 2
            q, err, margin = self._path_ik(where, _R_down(yaw))
            _, R = self.ik.fk(q)
            yaw_err = abs((np.arctan2(R[1, 0], R[0, 0]) - yaw + np.pi) % (2 * np.pi) - np.pi)
            if err > 0.005 or yaw_err > np.radians(1.0) or margin < 0.3:
                continue
            cost = abs(q[5]) if near_yaw is None else abs((yaw - near_yaw + np.pi) % (2 * np.pi) - np.pi)
            if best is None or cost < best[0]:
                best = (cost, yaw)
        if best is None:
            self.events.append("no_feasible_yaw")
            return base_yaw
        return best[1]

    def _choose_grasp_yaw(self, peg_yaw, where=None):
        if where is None:
            P = self._peg()
            where = P["peg_pos"] + np.array([0, 0, self.task.peg_height / 2 + self.style.hover])
        return self._choose_yaw(peg_yaw, where)

    def _seg(self, phase, p_goal, R_goal=None, speed=None, gripper=None, wait=0.0, min_t=0.4):
        speed = speed or self.style.speed
        p0 = self.plan[-1]["p1"] if self.plan else self.tcp_target
        R0 = self.plan[-1]["R1"] if self.plan else self.R_target
        R1 = R0 if R_goal is None else R_goal
        dist = float(np.linalg.norm(np.asarray(p_goal) - p0))
        ang = float(np.arccos(np.clip((np.trace(R1 @ R0.T) - 1) / 2, -1, 1)))
        T = max(min_t, 1.875 * max(dist / speed, ang / 1.2))
        self.plan.append(dict(phase=phase, p0=p0, p1=np.asarray(p_goal, float), R0=R0, R1=R1, T=T,
                              gripper=gripper, wait=wait))

    def _replan(self, what, keep_plan=False):
        if not keep_plan:
            self.plan = []
        self._segment, self._t = None, 0.0
        st = self.style
        P = self._peg()
        peg, peg_top = P["peg_pos"], P["peg_pos"][2] + self.task.peg_height / 2
        hole = P["hole_pos"]
        if what in ("approach", "regrasp"):
            self.hold = None
            self.grasp_yaw = self._choose_grasp_yaw(P["peg_yaw"])
            R = _R_down(self.grasp_yaw)
            off = np.array([*st.approach_offset, 0.0])
            above = np.array([peg[0], peg[1], peg_top + st.hover]) + off
            self._seg(what, above, R, gripper=GRIPPER_OPEN)
            self._seg("descend", [peg[0], peg[1], peg_top - st.grasp_below_top], R,
                      speed=st.speed * 0.6)
            self._seg("grasp", [peg[0], peg[1], peg_top - st.grasp_below_top], R,
                      gripper=GRIPPER_CLOSED, wait=st.close_wait)
            self._seg("lift", [peg[0], peg[1], peg_top + 0.10], R, speed=st.speed * 0.8)
        if what in ("approach", "regrasp", "transport"):
            hole_top = hole[2]
            hold = self._hold()
            rel = _wrap_quarter(P["peg_yaw"] - self.grasp_yaw) if what == "transport" else 0.0
            ## a gripper yaw that puts the peg's faces on the hole's -- any of
            ## four -- the nearest one the arm can hold OVER THE HOLE
            above_hole = np.array([hole[0], hole[1], hole_top + hold + 0.04])
            yaw = self._choose_yaw(P["hole_yaw"] - rel, above_hole, near_yaw=self.grasp_yaw)
            R = _R_down(yaw)
            self._seg("transport", [hole[0], hole[1], hole_top + hold + 0.04], R)
            self._seg("align", [hole[0], hole[1], hole_top + hold + 0.012], R, speed=st.speed * 0.4)
            self._seg("insert", [hole[0], hole[1], hole_top + hold - self.task.hole_depth + 0.005], R,
                      speed=st.insert_speed)
            self._seg("release", [hole[0], hole[1], hole_top + hold - self.task.hole_depth + 0.005], R,
                      gripper=GRIPPER_OPEN, wait=0.4)
            self._seg("retreat", [hole[0], hole[1], hole_top + hold + 0.08], R, speed=st.speed * 0.8)
        if what == "retry":
            R = self.R_target
            hold = self._hold()
            up = self.tcp_target + np.array([0, 0, 0.015])
            ## a takeover can find the peg well below the hole top; never
            ## re-centre lower than just above it
            up[2] = max(up[2], hole[2] + hold + 0.008)
            self._seg("retry", up, R, speed=0.05, min_t=0.3)
            fix = np.array([*(hole[:2] - P["peg_bottom"][:2]), 0.0])
            centred = up + fix
            self._seg("align", centred, R, speed=0.04, min_t=0.4)
            self._seg("insert", [centred[0], centred[1], hole[2] + hold - self.task.hole_depth + 0.005], R,
                      speed=st.insert_speed)
            self._seg("release", [centred[0], centred[1], hole[2] + hold - self.task.hole_depth + 0.005], R,
                      gripper=GRIPPER_OPEN, wait=0.4)
            self._seg("retreat", [centred[0], centred[1], hole[2] + hold + 0.08], R, speed=st.speed * 0.8)

    def _on_plan_empty(self) -> bool:
        """Called when the last segment has finished.  Return True to keep
        going (a subclass queued more segments), False to finish."""
        return False

    # ------------------------------------------------------------------ #
    def act(self, obs) -> np.ndarray:
        """The expert's INTENDED command for this tick (the training label).
        `self.executed` holds what should actually be sent to the sim; it
        differs only while the perturber is pushing."""
        dt = self.sim.control_dt
        P = obs["privileged"]
        if self._segment is None:
            if not self.plan and not self._on_plan_empty():
                self.done = True
                self.phase = "done"
                self.executed = np.concatenate([self.q_cmd, [self.gripper]])
                return self.executed.copy()
            self._segment = self.plan.pop(0)
            self._t = 0.0
            self.phase = self._segment["phase"]
        g = self._segment
        self._t += dt
        s = _min_jerk(self._t / g["T"])
        self.tcp_target = g["p0"] + s * (g["p1"] - g["p0"])
        ## orientation: slerp via rotation vector
        dR = Rot.from_matrix(g["R1"] @ g["R0"].T).as_rotvec()
        self.R_target = Rot.from_rotvec(s * dR).as_matrix() @ g["R0"]
        if g["gripper"] is not None and (self._t >= g["T"] * 0.5 or g["phase"] in ("approach", "regrasp", "clear")):
            self.gripper = g["gripper"]

        push, grip_override = (np.zeros(3), None)
        if self.perturber is not None:
            push, grip_override = self.perturber.step(self, P)
        self.perturbed = bool(np.any(push) or grip_override is not None)

        ## droop compensation: integrate the TCP error slowly.  Frozen while
        ## being pushed: the push is not droop, and winding the integral up
        ## against it would overshoot the other way once it ends.
        err = self.tcp_target - P["tcp_pos"]
        if self.perturbed:
            pass
        elif g["phase"] in ("align", "insert") and P.get("grasped"):
            ## near the hole, servo what matters -- the PEG's bottom onto the
            ## hole centre (a 2 deg tilt in the grasp moves the bottom of a
            ## 70 mm peg 2.4 mm, more than the clearance), like an operator
            ## watching the peg rather than the gripper
            err[:2] = P["hole_pos"][:2] - P["peg_bottom"][:2]
            self.correction[:2] = np.clip(self.correction[:2] + 0.15 * err[:2], -0.04, 0.04)
            self.correction[2] = np.clip(self.correction[2] + 0.08 * err[2], -0.04, 0.04)
        else:
            self.correction = np.clip(self.correction + 0.08 * err, -0.04, 0.04)
        q, _ = self.ik.solve(self.q_cmd, self.tcp_target + self.correction, self.R_target, iters=20)
        self.q_cmd = q
        intended = np.concatenate([self.q_cmd, [self.gripper]])
        if self.perturbed:
            q_push = q if not np.any(push) else self.ik.solve(
                q, self.tcp_target + self.correction + push, self.R_target, iters=20)[0]
            self.executed = np.concatenate([q_push, [self.gripper if grip_override is None else grip_override]])
        else:
            self.executed = intended.copy()

        ## segment finished?  check for recovery triggers at the boundaries
        if self._t >= g["T"] + g["wait"]:
            self._segment = None
            self._check_recovery(obs)
        elif g["phase"] in ("insert", "align") and self._stuck(obs):
            self._segment = None
            self._check_recovery(obs, force_retry=True)
        elif g["phase"] == "transport" and not obs["privileged"]["grasped"] and self._t > 0.5:
            self.events.append("dropped")
            self._segment = None
            self._recover_regrasp()
        return intended

    def _stuck(self, obs):
        p = obs["privileged"]
        return (p["peg_block_contacts"] > 0 and p["insert_depth_m"] < 0.004
                and np.linalg.norm(p["peg_hole_xy_m"]) > self.task.clearance / 2 + 0.001
                and self._t > 0.3)

    def _recover_regrasp(self):
        if self.regrasps >= 2:
            self.plan = []
            self.events.append("gave_up")
            return
        if self._peg()["peg_fallen"]:
            self.plan = []
            self.events.append("unrecoverable")
            return
        self.regrasps += 1
        self.gripper = GRIPPER_OPEN
        self.events.append("regrasp")
        self._replan("regrasp")

    def _check_recovery(self, obs, force_retry=False):
        p = obs["privileged"]
        ph = self.phase
        if ph == "lift" and p["grasped"]:
            self.hold = float(p["tcp_pos"][2] - p["peg_bottom"][2])
        if ph == "lift" and not p["grasped"]:
            self.events.append("missed_grasp")
            self._recover_regrasp()
        elif force_retry or (ph == "insert" and p["insert_depth_m"] < self.task.success_depth * 0.5):
            if self.retries < self.max_retries:
                self.retries += 1
                self.events.append("retry")
                self._replan("retry")
            else:
                self.events.append("gave_up")
        elif ph == "lift" and p["grasped"] and self.plan and self.plan[0]["phase"] == "transport":
            ## re-plan the transport with the peg's ACTUAL yaw in the fingers
            ## and the measured hold height
            self.plan = []
            self._replan("transport")
