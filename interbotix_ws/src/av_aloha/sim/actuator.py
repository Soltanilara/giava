"""Dynamixel X-series servo model: what the firmware does with a position goal.

WHY NOT MUJOCO'S <position> ACTUATOR
====================================
A <position kp kv> actuator is an ideal spring-damper to the goal.  The real
arm is not that, and the differences are exactly the things that make a
policy trained in sim misbehave on hardware:

  1. PROFILE.  The arms run a velocity-based profile (Drive_Mode bit 2
     clear).  The firmware does not chase a new goal directly; it builds a
     trapezoidal trajectory toward it, capped at Profile_Velocity
     (x 0.229 rev/min, PV=140 -> 3.36 rad/s) and Profile_Acceleration
     (x 214.577 rev/min^2).  A 50 Hz command stream is re-planned from the
     profile's own state at every new goal.
  2. P-ONLY POSITION LOOP, NO GRAVITY FEEDFORWARD.  Factory gains are
     Position_P_Gain = 800, I = D = 0.  The loop output is a PWM duty, so
     under gravity the arm DROOPS until the P term balances the load.  That
     is the ~1 cm "servo steady-state error" measured on 2026-08-18; it
     falls out of this model with no extra parameter.
  3. DC MOTOR WITH BACK-EMF.  Duty u in [-1, 1] into a geared DC motor gives
     tau = n_motors * tau_stall * (u - omega / omega_noload).  The back-EMF
     term is a large velocity-proportional damping that a spring-damper
     model has to fake with kv.
  4. LATENCY AND QUANTISATION.  A goal reaches the servo some ms after
     publish; joint_states is a 100 Hz sample of a 4096-count encoder.

Units follow the X-series e-manual control table:
    KP = Position_P_Gain / 128,  KI = Position_I_Gain / 65536,
    KD = Position_D_Gain / 16    (PWM units per encoder pulse)
    FF1 = Feedforward_1st_Gain / 4, FF2 = Feedforward_2nd_Gain / 4
    PWM 885 = 100 % duty.
Treat those scalings as the starting hypothesis.  sysid/fit_actuator.py
fits a per-joint torque_scale on top, which absorbs any constant error in
them, and the step-response data checks the shape.

PARAMETERS, AND WHICH ONES ARE MEASURED VS FITTED
=================================================
read off the motors (sysid/read_registers.py -> params/motor_registers.json):
    gains, profile velocity/acceleration, PWM limit, supply voltage, model
from the datasheet (12 V):
    XM540-W270  10.6 N m stall, 4.4 A stall, 30 rev/min no load
    XM430-W350   4.1 N m stall, 2.3 A stall, 46 rev/min no load
fitted (sysid/fit_actuator.py -> params/actuators.json):
    armature, frictionloss, damping (MuJoCo joint terms),
    torque_scale, latency_s
The vx300s motor assignment below (7x XM540 + 2x XM430, shoulder and elbow
doubled) is the Trossen spec; read_registers.py prints Model_Number for
every motor so it can be confirmed (XM540-W270 = 1120, XM430-W350 = 1020).
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

HERE = Path(__file__).resolve().parent
PARAMS_DIR = HERE / "params"
ACTUATORS_JSON = PARAMS_DIR / "actuators.json"
REGISTERS_JSON = PARAMS_DIR / "motor_registers.json"

COUNTS_PER_REV = 4096
RAD_PER_COUNT = 2 * np.pi / COUNTS_PER_REV
PWM_FULL = 885.0
PROFILE_VEL_UNIT = 0.229 * 2 * np.pi / 60.0           # rad/s per PV unit
PROFILE_ACC_UNIT = 214.577 * 2 * np.pi / 3600.0       # rad/s^2 per PA unit
VEL_REG_UNIT = 0.229 * 2 * np.pi / 60.0               # Present_Velocity unit

MOTORS = {
    "XM540-W270": {"stall_torque_nm": 10.6, "stall_current_a": 4.4, "no_load_rpm": 30.0},
    "XM430-W350": {"stall_torque_nm": 4.1, "stall_current_a": 2.3, "no_load_rpm": 46.0},
}

ARM_JOINTS = ["waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate"]

DEFAULT_PARAMS = {
    "_README": [
        "Actuator parameters for the RIGHT arm, one block per joint.",
        "DEFAULT = datasheet motors + armature/friction from MuJoCo Menagerie's",
        "ALOHA model, damping near zero because back-EMF supplies it here.",
        "sysid/fit_actuator.py overwrites this file with fitted values and",
        "records provenance; keep the old file if you want to compare."
    ],
    "provenance": "default: datasheet + menagerie armature, NOT fitted",
    "voltage": 12.0,
    "latency_s": 0.008,
    "control_hz": 1000.0,
    "registers": {
        "Position_P_Gain": 800, "Position_I_Gain": 0, "Position_D_Gain": 0,
        "Feedforward_1st_Gain": 0, "Feedforward_2nd_Gain": 0,
        "PWM_Limit": 885, "Profile_Velocity": 140, "Profile_Acceleration": 40,
        "_source": "factory defaults + cfg.moving_time/accel_time; replace with read_registers.py output"
    },
    "joints": {
        "waist":        {"motor": "XM540-W270", "n_motors": 1, "armature": 0.10, "frictionloss": 0.5, "damping": 0.2, "torque_scale": 1.0},
        "shoulder":     {"motor": "XM540-W270", "n_motors": 2, "armature": 0.395, "frictionloss": 1.0, "damping": 0.5, "torque_scale": 1.0},
        "elbow":        {"motor": "XM540-W270", "n_motors": 2, "armature": 0.383, "frictionloss": 0.6, "damping": 0.5, "torque_scale": 1.0},
        "forearm_roll": {"motor": "XM540-W270", "n_motors": 1, "armature": 0.14, "frictionloss": 0.3, "damping": 0.2, "torque_scale": 1.0},
        "wrist_angle":  {"motor": "XM540-W270", "n_motors": 1, "armature": 0.05, "frictionloss": 0.3, "damping": 0.2, "torque_scale": 1.0},
        "wrist_rotate": {"motor": "XM430-W350", "n_motors": 1, "armature": 0.008, "frictionloss": 0.1, "damping": 0.05, "torque_scale": 1.0}
    },
    "gripper": {
        "_note": "current-based position mode, Current_Limit 100 (x 2.69 mA). Force limit from the current limit through a linkage of (0.041-0.010)/1.5 m/rad per finger; MEASURE grip force with a scale to confirm.",
        "motor": "XM430-W350",
        "current_limit_ma": 269.0,
        "m_per_rad": 0.020667,
        "kp": 2000.0,
        "kd": 40.0,
        "open_stop_rad": -0.376
    }
}


def load_params(path: Optional[Path] = None) -> dict:
    """actuators.json merged over the defaults, then motor_registers.json
    (the values actually read off the servos) over the register block."""
    p = copy.deepcopy(DEFAULT_PARAMS)
    path = Path(path) if path else ACTUATORS_JSON
    if path.exists():
        user = json.loads(path.read_text())
        for k, v in user.items():
            if k == "joints":
                for j, jv in v.items():
                    p["joints"].setdefault(j, {}).update(jv)
            elif isinstance(v, dict) and isinstance(p.get(k), dict):
                p[k].update(v)
            else:
                p[k] = v
    if REGISTERS_JSON.exists():
        regs = json.loads(REGISTERS_JSON.read_text())
        summary = regs.get("arm_group_summary", {})
        if summary:
            p["registers"].update({k: v for k, v in summary.items() if not k.startswith("_")})
            p["registers"]["_source"] = f"read_registers.py ({regs.get('metadata', {}).get('date', '?')})"
        if regs.get("voltage_v"):
            p["voltage"] = float(regs["voltage_v"])
    return p


def save_params(params: dict, path: Optional[Path] = None) -> Path:
    path = Path(path) if path else ACTUATORS_JSON
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(params, indent=2) + "\n")
    return path


class ServoBank:
    """N Dynamixel position servos, vectorised.  One instance per arm.

    Call `set_goal(q_goal, t)` whenever a command is published (50 Hz) and
    `torque(q, qd, t, dt)` every physics step.  `observe(q, qd)` gives what
    joint_states would report (quantised position, register-unit velocity,
    current in mA)."""

    def __init__(self, params: dict, joints: Sequence[str] = ARM_JOINTS,
                 rng: Optional[np.random.Generator] = None):
        self.joints = list(joints)
        self.n = len(self.joints)
        self.params = params
        r = params["registers"]
        self.kp = r["Position_P_Gain"] / 128.0
        self.ki = r["Position_I_Gain"] / 65536.0
        self.kd = r["Position_D_Gain"] / 16.0
        self.ff1 = r.get("Feedforward_1st_Gain", 0) / 4.0
        self.ff2 = r.get("Feedforward_2nd_Gain", 0) / 4.0
        self.pwm_limit = float(r.get("PWM_Limit", PWM_FULL))
        pv, pa = r.get("Profile_Velocity", 0), r.get("Profile_Acceleration", 0)
        self.v_max = pv * PROFILE_VEL_UNIT if pv else np.inf
        self.a_max = pa * PROFILE_ACC_UNIT if pa else np.inf
        self.latency = float(params.get("latency_s", 0.0))
        self.ctrl_dt = 1.0 / float(params.get("control_hz", 1000.0))
        vscale = float(params.get("voltage", 12.0)) / 12.0

        js = [params["joints"][j] for j in self.joints]
        mot = [MOTORS[j["motor"]] for j in js]
        n_m = np.array([j["n_motors"] for j in js], float)
        scale = np.array([j.get("torque_scale", 1.0) for j in js], float)
        self.tau_stall = n_m * scale * vscale * np.array([m["stall_torque_nm"] for m in mot])
        self.omega0 = vscale * np.array([m["no_load_rpm"] for m in mot]) * 2 * np.pi / 60.0
        self.i_stall_ma = vscale * 1000.0 * np.array([m["stall_current_a"] for m in mot])
        self.reset(np.zeros(self.n))

    # ------------------------------------------------------------------ #
    def reset(self, q0: np.ndarray, t: float = 0.0):
        q0 = np.asarray(q0, float).copy()
        self.p_des = q0.copy()          # profile state
        self.v_des = np.zeros(self.n)
        self.a_des = np.zeros(self.n)
        self.goal = q0.copy()
        self.integral = np.zeros(self.n)
        self.prev_err = np.zeros(self.n)
        self.pending: List = []         # (t_arrive, goal)
        self.u = np.zeros(self.n)
        self._t_ctrl = t
        self.tau = np.zeros(self.n)

    def set_goal(self, q_goal, t: float):
        self.pending.append((t + self.latency, np.asarray(q_goal, float).copy()))

    # ------------------------------------------------------------------ #
    def _advance_profile(self, dt: float):
        """Online trapezoid toward self.goal from the current profile state."""
        e = self.goal - self.p_des
        if not np.isfinite(self.v_max) and not np.isfinite(self.a_max):
            self.p_des = self.goal.copy()
            self.v_des[:] = 0
            return
        a = self.a_max
        if np.isfinite(a):
            v_brake = np.sign(e) * np.sqrt(2 * a * np.abs(e))
            v_target = np.clip(v_brake, -self.v_max, self.v_max)
            dv = np.clip(v_target - self.v_des, -a * dt, a * dt)
            v_new = self.v_des + dv
        else:
            v_new = np.sign(e) * np.minimum(self.v_max, np.abs(e) / dt)
        step = v_new * dt
        overshoot = np.abs(step) >= np.abs(e)
        p_new = np.where(overshoot, self.goal, self.p_des + step)
        v_new = np.where(overshoot & (np.abs(v_new) < (a * dt if np.isfinite(a) else np.inf) * 2),
                         0.0, v_new)
        self.a_des = (v_new - self.v_des) / dt
        self.v_des = v_new
        self.p_des = p_new

    def torque(self, q: np.ndarray, qd: np.ndarray, t: float, dt: float) -> np.ndarray:
        """Joint torque for one physics step of length dt ending at t."""
        while self.pending and self.pending[0][0] <= t:
            self.goal = self.pending.pop(0)[1]
        ## The firmware loop runs at ctrl_dt; the PWM it computes is held
        ## between updates (zero-order hold), which matters for stability.
        while self._t_ctrl + self.ctrl_dt <= t + 1e-12:
            self._t_ctrl += self.ctrl_dt
            self._advance_profile(self.ctrl_dt)
            q_meas = np.round(q / RAD_PER_COUNT) * RAD_PER_COUNT
            err = (self.p_des - q_meas) / RAD_PER_COUNT          # pulses
            self.integral += err
            d_err = err - self.prev_err
            self.prev_err = err
            pwm = (self.kp * err + self.ki * self.integral + self.kd * d_err
                   + self.ff1 * self.v_des / VEL_REG_UNIT
                   + self.ff2 * self.a_des / VEL_REG_UNIT * self.ctrl_dt)
            pwm = np.clip(pwm, -self.pwm_limit, self.pwm_limit)
            self.u = pwm / PWM_FULL
        self.tau = self.tau_stall * (self.u - qd / self.omega0)
        return self.tau

    def current_ma(self, qd: np.ndarray) -> np.ndarray:
        """Present_Current of the MASTER motor, mA (what joint_states.effort shows)."""
        return self.i_stall_ma * (self.u - qd / self.omega0)

    def observe(self, q: np.ndarray, qd: np.ndarray):
        pos = np.round(q / RAD_PER_COUNT) * RAD_PER_COUNT
        vel = np.round(qd / VEL_REG_UNIT) * VEL_REG_UNIT
        return pos, vel, self.current_ma(qd)


class GripperServo:
    """XM430 in current-based position mode, expressed on the finger joint.

    Commands and observations are the gripper MOTOR angle (gripper.py:
    0.0 open, -1.5 closed), the same units the datasets record.  The finger
    travel maps linearly (calibration/kinematics.py): finger = 0.010 +
    (angle + 1.5) / 1.5 * 0.031 m.  The real open stop is mechanical at
    -0.376 rad (servo reports that when commanded 0.0)."""

    CLOSED_RAD = -1.5
    OPEN_RAD = 0.0
    FINGER_CLOSED_M = 0.010
    FINGER_OPEN_M = 0.041

    def __init__(self, params: dict):
        g = params["gripper"]
        m = MOTORS[g["motor"]]
        self.m_per_rad = float(g["m_per_rad"])
        tau_max = m["stall_torque_nm"] * float(g["current_limit_ma"]) / (1000.0 * m["stall_current_a"])
        ## virtual work, two fingers each moving m_per_rad per motor radian
        self.force_max = tau_max / (2.0 * self.m_per_rad)
        self.kp = float(g["kp"])
        self.kd = float(g["kd"])
        self.goal_m = self.angle_to_finger(self.OPEN_RAD)

    @classmethod
    def angle_to_finger(cls, angle):
        frac = (np.asarray(angle, float) - cls.CLOSED_RAD) / (cls.OPEN_RAD - cls.CLOSED_RAD)
        return cls.FINGER_CLOSED_M + frac * (cls.FINGER_OPEN_M - cls.FINGER_CLOSED_M)

    @classmethod
    def finger_to_angle(cls, finger):
        frac = (np.asarray(finger, float) - cls.FINGER_CLOSED_M) / (cls.FINGER_OPEN_M - cls.FINGER_CLOSED_M)
        return cls.CLOSED_RAD + frac * (cls.OPEN_RAD - cls.CLOSED_RAD)

    def set_goal(self, angle):
        self.goal_m = float(self.angle_to_finger(angle))

    def force(self, x: float, xd: float) -> float:
        return float(np.clip(self.kp * (self.goal_m - x) - self.kd * xd,
                             -self.force_max, self.force_max))
