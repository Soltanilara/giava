"""Push the expert off its path for a moment, and record what it WANTED.

This is DART (Laskey et al. 2017, "Disturbances for Augmenting Robot
Trajectories"): a scripted demonstrator only ever visits its own nominal
states, so a policy trained on it has never seen the states its own small
errors lead to.  Injecting a disturbance while recording the demonstrator's
INTENDED action from the disturbed state gives exactly those states, each
labelled with the correction.  No policy is needed to collect it, which is
why it is the cheap baseline for "how much does correction data help"
before any intervention rounds.

Two kinds, both applied ON TOP of the expert's own command:
  push   a smooth sideways (and a little vertical) displacement of the TCP
         target, half-sine in time, 1-3 cm, 0.5-1.2 s.  Off the path during
         approach / descend / transport / align: the grasp lands off-centre
         or the peg hits the hole edge, and the expert's normal closed loop
         (and, if it comes to that, its regrasp / retry) brings it back.
  slip   the gripper opens for 0.25-0.4 s while carrying the peg.  The peg
         drops; the expert notices and re-grasps.

While a perturbation is active, `expert.executed` (sent to the sim) differs
from the expert's return value (the label), and `expert.perturbed` is True
so the frame is flagged in the trajectory.  Everything outside the windows
is plain expert data.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

PUSH_PHASES = ("approach", "regrasp", "descend", "transport", "align")
SLIP_PHASES = ("transport",)


@dataclass
class _Event:
    kind: str
    phase: str
    frac: float                 # where in that phase's segment it starts
    duration: float
    vec: np.ndarray             # push direction * amplitude (m)
    t0: Optional[float] = None  # expert time it started
    done: bool = False


@dataclass
class Perturber:
    rng: np.random.Generator
    p_push: float = 0.8              # chance an episode gets at least one push
    p_slip: float = 0.25             # chance it gets a slip
    max_pushes: int = 2
    amplitude: Tuple[float, float] = (0.010, 0.030)
    duration: Tuple[float, float] = (0.5, 1.2)
    slip_duration: Tuple[float, float] = (0.25, 0.4)
    events: List[_Event] = field(default_factory=list)

    def reset(self):
        r = self.rng
        self.events = []
        self._time = 0.0
        if r.random() < self.p_push:
            for _ in range(int(r.integers(1, self.max_pushes + 1))):
                d = r.normal(size=3) * [1.0, 1.0, 0.3]
                d /= np.linalg.norm(d)
                self.events.append(_Event("push", str(r.choice(PUSH_PHASES)), float(r.uniform(0.1, 0.7)),
                                          float(r.uniform(*self.duration)), d * r.uniform(*self.amplitude)))
        if r.random() < self.p_slip:
            self.events.append(_Event("slip", "transport", float(r.uniform(0.2, 0.6)),
                                      float(r.uniform(*self.slip_duration)), np.zeros(3)))

    def step(self, expert, P) -> Tuple[np.ndarray, Optional[float]]:
        """(TCP offset to add, gripper override or None) for this tick."""
        self._time += expert.sim.control_dt
        seg = expert._segment
        push = np.zeros(3)
        grip = None
        for e in self.events:
            if e.done:
                continue
            if e.t0 is None:
                if (seg is not None and expert.phase == e.phase and expert._t >= e.frac * seg["T"]
                        and (e.kind != "slip" or P["grasped"])):
                    e.t0 = self._time
                    expert.events.append(f"perturb_{e.kind}")
                else:
                    continue
            u = (self._time - e.t0) / e.duration
            if u >= 1.0:
                e.done = True
                continue
            if e.kind == "push":
                push = push + e.vec * np.sin(np.pi * u)
            else:
                grip = 0.0                 # GRIPPER_OPEN
        return push, grip

    def describe(self):
        return [{"kind": e.kind, "phase": e.phase, "frac": round(e.frac, 3), "duration": round(e.duration, 3),
                 "vec_m": np.round(e.vec, 4).tolist(), "fired": e.t0 is not None} for e in self.events]
