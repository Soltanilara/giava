"""Scripted PLAY: the arm doing a random sequence of small things with the
peg and the block, each with an instruction in words.

Why (Ian's "interaction data" + "scripts to automate the robot doing random
things"): demonstrations of the task only cover the states on the way to
success.  Play covers the rest of the scene -- the peg placed somewhere
new, the gripper hovering over the wrong thing, the peg pulled back out of
the hole -- and every segment says what it is doing, so it doubles as
language-conditioned data.  It is the cheapest source of diverse,
densely-annotated interaction there is: no human, no policy.

Primitives (chosen at random among the ones that make sense right now):
  reach       move the gripper to a random point above the table
  hover_peg   move above the peg                  (peg upright, not held)
  hover_hole  move above the hole
  pick        pick the peg up (or pull it out of the hole)
  place       put the held peg down somewhere free on the table
  insert      insert the held peg into the hole   (the task itself)

With probability `p_finish_task` the episode ends with pick -> insert, so
play episodes also contain the task done from unusual starting states.

Motion and recovery are PegExpert's: the same IK, droop correction,
minimum-jerk segments and phase names (approach/descend/grasp/lift for a
pick, transport/align/insert/... for an insert), so tasks/labels.py and the
stage tracker read play frames exactly like task frames.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np

from tasks.expert import GRIPPER_CLOSED, GRIPPER_OPEN, PegExpert, _R_down
from tasks.peg_insertion import RIGHT_BASE_XY


def _side_words(d_world) -> str:
    """Where a point is relative to a reference, in OPERATOR terms
    (world +x = operator's left, world -y = forward; see labels.py)."""
    left, fwd = float(d_world[0]), float(-d_world[1])
    if abs(left) >= abs(fwd):
        return "to the left of" if left > 0 else "to the right of"
    return "in front of" if fwd > 0 else "behind"


class PlayAgent(PegExpert):
    PRIMITIVES = ("reach", "hover_peg", "hover_hole", "pick", "place", "insert")

    def __init__(self, sim, task, rng=None, n_primitives=(3, 7), p_finish_task: float = 0.5, **kw):
        self.n_range = n_primitives
        self.p_finish_task = p_finish_task
        super().__init__(sim, task, rng, **kw)

    def reset(self):
        super().reset()                         # plans the full task; drop it
        self.plan, self._segment = [], None
        self.n_target = int(self.rng.integers(self.n_range[0], self.n_range[1] + 1))
        self.finish_task = bool(self.rng.random() < self.p_finish_task)
        self.history: List[Dict] = []
        self.primitive = None
        self.primitive_text = None

    # ------------------------------------------------------------------ #
    def _state(self):
        P = self._peg()
        ## insert_depth is hole-top height minus peg-bottom height: it only
        ## means "in the hole" when the peg is over the hole
        return P, dict(holding=P["grasped"], fallen=P["peg_fallen"],
                       in_hole=P["insert_depth_m"] > 0.003 and np.linalg.norm(P["peg_hole_xy_m"]) < 0.01)

    def _feasible(self, s) -> Dict[str, float]:
        if s["fallen"]:
            return {"reach": 1.0, "hover_hole": 0.5}
        if s["holding"]:
            return {"insert": 0.4, "place": 0.35, "hover_hole": 0.1, "reach": 0.15}
        if s["in_hole"]:
            return {"pick": 0.4, "reach": 0.3, "hover_hole": 0.3}
        return {"pick": 0.45, "hover_peg": 0.2, "hover_hole": 0.1, "reach": 0.25}

    def _choose(self) -> str:
        P, s = self._state()
        n_done = len(self.history)
        if self.finish_task and n_done >= self.n_target - 2 and not s["fallen"]:
            ## the last two: get the peg in hand, then do the task
            if s["holding"]:
                return "insert"
            return "pick"
        w = self._feasible(s)
        names = list(w)
        p = np.array([w[k] for k in names])
        return str(self.rng.choice(names, p=p / p.sum()))

    def _on_plan_empty(self) -> bool:
        if self.primitive is not None:
            self._finish_primitive()
        P, s = self._state()
        last_was_insert = self.history and self.history[-1]["primitive"] == "insert"
        if len(self.history) >= self.n_target or s["fallen"] or (self.finish_task and last_was_insert):
            return False
        self._start_primitive(self._choose())
        return bool(self.plan)

    # ------------------------------------------------------------------ #
    def _free_spot(self, P):
        """A table point for the peg: in the spawn region, clear of the block."""
        t = self.task
        for _ in range(200):
            xy = np.array([self.rng.uniform(*t.x_range), self.rng.uniform(*t.y_range)])
            r = np.linalg.norm(xy - RIGHT_BASE_XY)
            if t.reach[0] <= r <= t.reach[1] and np.linalg.norm(xy - P["hole_pos"][:2]) >= t.min_separation:
                return xy
        return None

    def _start_primitive(self, name):
        P = self._peg()
        st = self.style
        here = self.tcp_target
        R_here = _R_down(self.grasp_yaw) if self.grasp_yaw is not None else self.R_target
        peg, hole = P["peg_pos"], P["hole_pos"]
        peg_top = peg[2] + self.task.peg_height / 2
        self.primitive = name
        self.primitive_start = dict(peg_xy=peg[:2].copy(), tick=self.sim.tick)
        self._goal = None
        if name == "reach":
            t = self.task
            goal = np.array([self.rng.uniform(*t.x_range), self.rng.uniform(*t.y_range),
                             self.rng.uniform(0.10, 0.22)])
            yaw = self.rng.uniform(-np.pi / 4, np.pi / 4)
            self._seg("reach", goal, _R_down(yaw))
            self._goal = goal
            d = goal - here
            word = (("left" if d[0] > 0 else "right") if abs(d[0]) >= abs(d[1])
                    else ("forward" if d[1] < 0 else "back"))
            self.primitive_text = f"move the gripper {word} over the table"
        elif name == "hover_peg":
            yaw = self._choose_grasp_yaw(P["peg_yaw"])
            goal = np.array([peg[0], peg[1], peg_top + st.hover])
            self._seg("approach", goal, _R_down(yaw), gripper=GRIPPER_OPEN)
            self._goal = goal
            self.primitive_text = "move above the red peg"
        elif name == "hover_hole":
            z = hole[2] + (self._hold() + 0.05 if P["grasped"] else st.hover + 0.03)
            goal = np.array([hole[0], hole[1], z])
            yaw = P["hole_yaw"] + np.round((np.arctan2(R_here[1, 0], R_here[0, 0]) - P["hole_yaw"])
                                           / (np.pi / 2)) * (np.pi / 2)
            ## "carry", not "transport": PegExpert.act treats losing the peg
            ## during "transport" as a drop and re-plans the whole task
            self._seg("carry" if P["grasped"] else "reach", goal, _R_down(yaw))
            self._goal = goal
            self.primitive_text = "move above the hole in the blue block"
        elif name == "pick":
            in_hole = self._state()[1]["in_hole"]
            ## out of the hole, grip higher so the fingers stay off the block
            below = min(st.grasp_below_top, 0.014) if in_hole else st.grasp_below_top
            self.hold = None
            self.grasp_yaw = self._choose_grasp_yaw(P["peg_yaw"])
            R = _R_down(self.grasp_yaw)
            self._seg("approach", [peg[0], peg[1], peg_top + st.hover], R, gripper=GRIPPER_OPEN)
            self._seg("descend", [peg[0], peg[1], peg_top - below], R, speed=st.speed * 0.6)
            self._seg("grasp", [peg[0], peg[1], peg_top - below], R, gripper=GRIPPER_CLOSED, wait=st.close_wait)
            self._seg("lift", [peg[0], peg[1], peg_top + 0.10], R, speed=st.speed * 0.8)
            self.primitive_text = "pull the peg out of the hole" if in_hole else "pick up the red peg"
        elif name == "place":
            xy = self._free_spot(P)
            if xy is None:
                self.primitive = None
                return
            hold = self._hold()
            R = R_here
            self._seg("carry", [xy[0], xy[1], hold + 0.06], R)
            self._seg("lower", [xy[0], xy[1], hold + 0.003], R, speed=st.speed * 0.4)
            self._seg("release", [xy[0], xy[1], hold + 0.003], R, gripper=GRIPPER_OPEN, wait=0.4)
            self._seg("retreat", [xy[0], xy[1], hold + 0.09], R, speed=st.speed * 0.8)
            self._goal = np.array([xy[0], xy[1], 0.0])
            self.primitive_text = f"put the peg down {_side_words(np.r_[xy, 0] - hole)} the blue block"
        elif name == "insert":
            self._replan("transport", keep_plan=True)
            self.primitive_text = "insert the peg into the hole"
        self.events.append(f"play_{name}")

    def _finish_primitive(self):
        P = self.sim.privileged()          # task state + TCP pose
        name = self.primitive
        if name == "pick":
            ok = P["grasped"]
        elif name == "place":
            ok = (not P["grasped"] and not P["peg_fallen"] and P["peg_tilt_deg"] < 10
                  and np.linalg.norm(P["peg_pos"][:2] - self._goal[:2]) < 0.03)
        elif name == "insert":
            ok = P["success"]
        else:
            ok = bool(self._goal is not None and np.linalg.norm(P["tcp_pos"] - self._goal) < 0.03)
        self.history.append({"primitive": name, "text": self.primitive_text, "ok": bool(ok),
                             "start_tick": self.primitive_start["tick"], "end_tick": self.sim.tick})
        self.primitive = None

    def _check_recovery(self, obs, force_retry=False):
        p = obs["privileged"]
        if self.primitive == "pick":
            if self.phase == "lift" and p["grasped"]:
                self.hold = float(p["tcp_pos"][2] - p["peg_bottom"][2])
            elif self.phase == "lift":
                ## a missed pick is just a missed pick in play: note it, move on
                self.events.append("missed_grasp")
            return
        if self.primitive == "insert":
            super()._check_recovery(obs, force_retry)
            ## a regrasp re-plans the whole task; that is still "insert"
