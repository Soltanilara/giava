"""Excitation programs for actuator system identification.

Pure numpy, no ROS: the SAME definitions drive the real arm (excite_real.py),
the sim dry run that checks them first, and the sim replay inside
fit_actuator.py.  A program is a list of Segments; a Segment is a (T, 6)
joint-goal stream at the control rate plus a (T,) gripper stream, starting
and ending at the home pose.

WHAT EACH PROGRAM IDENTIFIES
============================
  hold        servo droop and current at rest under gravity      torque_scale
  poses       droop vs gravity load at 6 static configurations   torque_scale, link masses
  steps       single-tick goal jumps (like a re-anchor): the     profile, P loop,
              firmware profile + P loop + back-EMF together      latency
  chirp       sine sweep 0.2 -> 3 Hz, amplitude kept INSIDE the  armature, damping
              profile caps so the plant, not the profile, shows
  ramps       constant-speed sweeps at 3 speeds each way          frictionloss vs damping
  reversal    goal flips while the joint is still moving         profile re-planning
  multisine   all joints at once, random phases                  VALIDATION ONLY
  gripper     open/close cycles on nothing                       gripper kp / force

Fit on steps/chirp/ramps/poses; judge on multisine and on recorded teleop
episodes the fit never saw.  A fit that only looks good on its own
training segments has not shown anything.

AMPLITUDES
==========
Per-joint `SAFE_RANGE` is the excursion around home, and every program is
clipped to it, then scaled by --scale.  These are deliberately small
(~0.25-0.8 rad); the dry run in excite_real.py checks the swept TCP height
against the table before anything moves.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Sequence

import numpy as np

JOINTS = ["waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate"]
GRIPPER_OPEN, GRIPPER_CLOSED = 0.0, -1.5

## Excursion allowed around home, rad (one side).  Shoulder and elbow are
## small because they move the TCP vertically.
SAFE_RANGE = np.array([0.50, 0.22, 0.25, 0.60, 0.45, 0.80])

## The servo profile cap (PV=140 -> 3.36 rad/s, PA=40 -> 15 rad/s^2); chirp
## amplitudes stay under 70 % of both so the command is followable.
V_CAP, A_CAP = 3.36, 15.0

FIT_KINDS = ("hold", "poses", "steps", "chirp", "ramps", "reversal")
VALIDATION_KINDS = ("multisine",)


@dataclass
class Segment:
    name: str
    kind: str
    joint: int                 # -1 = several / none
    q: np.ndarray              # (T, 6) goals
    g: np.ndarray              # (T,) gripper goals
    meta: Dict = field(default_factory=dict)

    @property
    def duration(self) -> float:
        return len(self.q) * self.meta.get("dt", 0.02)


def _hold(q0, seconds, dt):
    return np.tile(q0, (max(1, int(round(seconds / dt))), 1))


def _smooth_move(qa, qb, dt, speed=0.6):
    """Min-jerk move between two poses at a gentle peak joint speed."""
    d = np.max(np.abs(qb - qa))
    T = max(0.4, 1.875 * d / speed)
    t = np.arange(0, T, dt) / T
    s = 10 * t ** 3 - 15 * t ** 4 + 6 * t ** 5
    return qa + s[:, None] * (qb - qa)


def _seg(name, kind, joint, q, dt, g=None, **meta):
    g = np.full(len(q), GRIPPER_OPEN) if g is None else g
    meta["dt"] = dt
    return Segment(name, kind, joint, np.asarray(q, float), np.asarray(g, float), meta)


def hold(q0, dt, seconds=4.0):
    return [_seg("hold", "hold", -1, _hold(q0, seconds, dt), dt)]


def poses(q0, dt, scale=1.0):
    """Static configurations that load shoulder/elbow/wrist differently."""
    offs = np.array([
        [0, 0, 0, 0, 0, 0],
        [0, +0.18, -0.10, 0, -0.30, 0],
        [0, -0.18, +0.20, 0, +0.30, 0],
        [0, +0.10, +0.22, 0, -0.40, 0],
        [0, -0.15, -0.15, 0, +0.40, 0],
        [0.4, 0.05, 0.05, 0.5, 0.2, 0.6],
    ]) * scale
    offs = np.clip(offs, -SAFE_RANGE, SAFE_RANGE)
    q, prev = [], q0
    for o in offs:
        tgt = q0 + o
        q.append(_smooth_move(prev, tgt, dt))
        q.append(_hold(tgt, 2.5, dt))
        prev = tgt
    q.append(_smooth_move(prev, q0, dt))
    return [_seg("poses", "poses", -1, np.concatenate(q), dt, offsets=offs.tolist())]


def steps(q0, dt, j, scale=1.0, hold_s=1.2):
    ## <= 0.40: interbotix refuses a one-tick jump over pi rad/s x 0.14 s = 0.44 rad
    amps = np.array([0.05, -0.05, 0.12, -0.12, 0.25, -0.25, 0.40, -0.40]) * scale
    amps = amps[np.abs(amps) <= SAFE_RANGE[j] + 1e-9]
    q = [_hold(q0, 0.6, dt)]
    for a in amps:
        tgt = q0.copy()
        tgt[j] += a
        q.append(_hold(tgt, hold_s, dt))
        q.append(_hold(q0, hold_s, dt))
    return [_seg(f"steps_{JOINTS[j]}", "steps", j, np.concatenate(q), dt, amps=amps.tolist())]


def chirp(q0, dt, j, scale=1.0, f0=0.2, f1=3.0, T=20.0):
    t = np.arange(0, T, dt)
    k = np.log(f1 / f0) / T                        # exponential sweep
    phase = 2 * np.pi * f0 * (np.exp(k * t) - 1) / k
    f = f0 * np.exp(k * t)
    amp = np.minimum.reduce([np.full_like(t, SAFE_RANGE[j] * 0.6 * scale),
                             0.7 * V_CAP / (2 * np.pi * f),
                             0.7 * A_CAP / (2 * np.pi * f) ** 2])
    ramp = np.clip(t / 1.0, 0, 1) * np.clip((T - t) / 1.0, 0, 1)
    q = np.tile(q0, (len(t), 1))
    q[:, j] += ramp * amp * np.sin(phase)
    q = np.concatenate([_hold(q0, 0.6, dt), q, _hold(q0, 0.8, dt)])
    return [_seg(f"chirp_{JOINTS[j]}", "chirp", j, q, dt, f0=f0, f1=f1)]


def ramps(q0, dt, j, scale=1.0, speeds=(0.25, 0.7, 1.5)):
    A = SAFE_RANGE[j] * 0.9 * scale
    q = [_hold(q0, 0.5, dt), _smooth_move(q0, q0 - np.eye(6)[j] * A, dt)]
    cur = q0 - np.eye(6)[j] * A
    for v in speeds:
        for sgn in (+1, -1):
            n = int(round(2 * A / v / dt))
            seg = np.tile(cur, (n, 1))
            seg[:, j] = cur[j] + sgn * np.linspace(0, 2 * A, n)
            q.append(seg)
            cur = seg[-1].copy()
            q.append(_hold(cur, 0.5, dt))
    q.append(_smooth_move(cur, q0, dt))
    return [_seg(f"ramps_{JOINTS[j]}", "ramps", j, np.concatenate(q), dt, speeds=list(speeds))]


def reversal(q0, dt, j, scale=1.0):
    A = min(SAFE_RANGE[j] * 0.8 * scale, 0.40)        # driver refuses > 0.44 rad/tick
    q = [_hold(q0, 0.6, dt)]
    for flip_after in (0.08, 0.16, 0.30):           # s after the jump
        tgt = q0.copy()
        tgt[j] += A
        q.append(_hold(tgt, flip_after, dt))
        q.append(_hold(q0, 1.2, dt))
    return [_seg(f"reversal_{JOINTS[j]}", "reversal", j, np.concatenate(q), dt)]


def multisine(q0, dt, scale=1.0, T=25.0, seed=7):
    rng = np.random.default_rng(seed)
    t = np.arange(0, T, dt)
    q = np.tile(q0, (len(t), 1))
    freqs = np.array([0.15, 0.31, 0.53, 0.87, 1.37, 2.1])
    ramp = np.clip(t / 1.5, 0, 1) * np.clip((T - t) / 1.5, 0, 1)
    for j in range(6):
        ph = rng.uniform(0, 2 * np.pi, len(freqs))
        a = SAFE_RANGE[j] * 0.35 * scale / np.sqrt(len(freqs))
        sig = sum(np.minimum(a, 0.5 * V_CAP / (2 * np.pi * f / 1)) * np.sin(2 * np.pi * f * t + p)
                  for f, p in zip(freqs, ph))
        q[:, j] += ramp * sig
    return [_seg("multisine", "multisine", -1, np.concatenate([_hold(q0, 0.6, dt), q]), dt, seed=seed)]


def gripper(q0, dt, cycles=3):
    g = []
    for _ in range(cycles):
        g += [GRIPPER_OPEN] * int(1.5 / dt) + [GRIPPER_CLOSED] * int(1.5 / dt)
    g += [-0.75] * int(1.5 / dt) + [GRIPPER_OPEN] * int(1.5 / dt)
    g = np.array(g)
    return [_seg("gripper", "gripper", -1, np.tile(q0, (len(g), 1)), dt, g=g)]


def build(names: Sequence[str], q0, dt=0.02, scale=1.0, joints=range(6)) -> List[Segment]:
    """Named programs -> segments.  'standard' = everything."""
    q0 = np.asarray(q0, float)
    names = list(names)
    if "standard" in names:
        names = ["hold", "poses", "steps", "chirp", "ramps", "reversal", "multisine", "gripper"]
    segs: List[Segment] = []
    for n in names:
        if n == "hold":
            segs += hold(q0, dt)
        elif n == "poses":
            segs += poses(q0, dt, scale)
        elif n == "multisine":
            segs += multisine(q0, dt, scale)
        elif n == "gripper":
            segs += gripper(q0, dt)
        elif n in ("steps", "chirp", "ramps", "reversal"):
            fn = {"steps": steps, "chirp": chirp, "ramps": ramps, "reversal": reversal}[n]
            for j in joints:
                segs += fn(q0, dt, j, scale)
        else:
            raise KeyError(f"unknown program '{n}'")
    return segs


def total_seconds(segs: Sequence[Segment]) -> float:
    return sum(s.duration for s in segs)
