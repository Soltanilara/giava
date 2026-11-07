"""Dense per-frame annotations from sim ground truth.

The point (Ian's dense-label idea + Devi's VLM labeller): in sim every
quantity a VLM would be asked to describe is KNOWN, so sim episodes come
with exact labels.  They serve two purposes:
  1. ground truth to score / fine-tune a VLM labeller before it is trusted
     on real episodes
  2. language conditioning for the policy ("move left", "re-centre over
     the hole") straight from the data

Direction words are in OPERATOR terms, from the operator seat, the same as
FRAMES.md:  world +x = operator's LEFT, world -y = FORWARD (away), +z = UP.

One label record per frame:
  phase           expert phase (approach, descend, grasp, lift, transport,
                  align, insert, release, retreat, regrasp, retry, done)
  gripper         open | closing | closed, aperture_mm
  rel_tcp_peg_cm  where the peg is relative to the fingertips, operator axes
  rel_peg_hole_cm where the peg's bottom is relative to the hole centre
  contacts        fingers_on_peg, peg_on_block, peg_on_table
  state           grasped, inserted_depth_mm, peg_tilt_deg, yaw_error_deg
  events          this frame's events: grasp_acquired, grasp_lost,
                  hit_hole_edge, insert_progress, success
  error           what is wrong right now, if anything (or null)
  hint            the correction an operator would give, in words
  text            one sentence combining phase, relation and hint
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np


def _wrap_quarter(a):
    return (a + np.pi / 4) % (np.pi / 2) - np.pi / 4


def operator_axes_cm(v_world) -> Dict[str, float]:
    v = np.asarray(v_world, float) * 100.0
    return {"left": round(float(v[0]), 1), "forward": round(float(-v[1]), 1), "up": round(float(v[2]), 1)}


def _direction_words(d: Dict[str, float], tol_cm: float) -> str:
    """Instruction that moves the gripper TOWARD a target offset `d`."""
    parts = []
    for key, pos, neg in (("left", "left", "right"), ("forward", "forward", "back"), ("up", "up", "down")):
        v = d[key]
        if abs(v) >= tol_cm:
            parts.append(f"{pos if v > 0 else neg} {abs(v):.1f} cm")
    return "move " + ", ".join(parts) if parts else "hold position"


class Labeler:
    def __init__(self, task):
        self.task = task
        self.prev = None

    def reset(self):
        self.prev = None

    def __call__(self, obs, expert) -> Dict:
        p = obs["privileged"]
        tcp = p["tcp_pos"]
        rel_tp = operator_axes_cm(p["peg_pos"] + np.array([0, 0, self.task.peg_height / 2 - 0.022]) - tcp)
        rel_ph = operator_axes_cm(p["peg_bottom"] - p["hole_pos"])
        aperture = float(2 * (p["finger_m"] - 0.010) * 1000)
        g_cmd = float(expert.gripper) if expert is not None else 0.0
        gripper = "open" if g_cmd > -0.75 else ("closed" if aperture < self.task.peg_side * 1000 + 3 else "closing")
        yaw_err = float(np.degrees(_wrap_quarter(p["peg_yaw"] - p["hole_yaw"])))
        phase = expert.phase if expert is not None else "unknown"

        events = []
        prev = self.prev
        if prev is not None:
            if p["grasped"] and not prev["grasped"]:
                events.append("grasp_acquired")
            if prev["grasped"] and not p["grasped"] and p["peg_bottom"][2] > 0.005:
                events.append("grasp_lost")
            if p["peg_block_contacts"] and not prev["peg_block_contacts"] and p["insert_depth_m"] < 0.003:
                events.append("hit_hole_edge")
            if p["success"] and not prev["success"]:
                events.append("success")
        error, hint = None, None
        clear_cm = self.task.clearance * 100 / 2
        if phase in ("approach", "descend", "regrasp") and not p["grasped"]:
            horiz = {k: v for k, v in rel_tp.items()}
            if phase == "descend" and np.hypot(rel_tp["left"], rel_tp["forward"]) > 0.6:
                error = "fingers not centred on the peg"
            hint = _direction_words(horiz if phase != "descend" else {**horiz, "up": 0.0}, 0.3)
        elif phase in ("lift", "transport") and not p["grasped"] and p["peg_bottom"][2] < 0.01:
            error = "peg not in the gripper"
            hint = "open the gripper and go back to the peg"
        elif phase in ("transport", "align", "insert", "retry") and p["grasped"]:
            target = {"left": -rel_ph["left"], "forward": -rel_ph["forward"], "up": 0.0}
            if np.hypot(rel_ph["left"], rel_ph["forward"]) > clear_cm and p["insert_depth_m"] > -0.01:
                error = ("peg is on the edge of the hole" if p["peg_block_contacts"]
                         else "peg about to miss the hole")
            if abs(yaw_err) > 3:
                error = (error + "; " if error else "") + f"peg rotated {yaw_err:+.0f} deg from the hole"
            hint = _direction_words(target, 0.1 if phase != "transport" else 0.5)
            if phase == "insert" and not error:
                hint = "push down slowly"
        rel_txt = ""
        if not p["grasped"]:
            rel_txt = (f"peg is {abs(rel_tp['left']):.1f} cm {'left' if rel_tp['left'] > 0 else 'right'}, "
                       f"{abs(rel_tp['forward']):.1f} cm {'forward' if rel_tp['forward'] > 0 else 'back'} "
                       f"and {abs(rel_tp['up']):.1f} cm {'above' if rel_tp['up'] > 0 else 'below'} the fingertips")
        else:
            rel_txt = (f"peg bottom is {abs(rel_ph['left']):.1f} cm {'left' if rel_ph['left'] > 0 else 'right'}, "
                       f"{abs(rel_ph['forward']):.1f} cm {'forward' if rel_ph['forward'] > 0 else 'back'} of the hole "
                       f"and {abs(rel_ph['up']):.1f} cm {'above' if rel_ph['up'] > 0 else 'below'} its top")
        text = f"{phase}: {rel_txt}" + (f"; {error}" if error else "") + (f"; {hint}" if hint else "")

        rec = {
            "phase": phase, "gripper": gripper, "aperture_mm": round(aperture, 1),
            "rel_tcp_peg_cm": rel_tp, "rel_peg_hole_cm": rel_ph,
            "contacts": {"fingers_on_peg": int(p["finger_peg_contacts"]),
                         "peg_on_block": int(p["peg_block_contacts"]),
                         "peg_on_table": int(p["peg_table_contacts"])},
            "state": {"grasped": bool(p["grasped"]), "inserted_depth_mm": round(p["insert_depth_m"] * 1000, 1),
                      "peg_tilt_deg": round(p["peg_tilt_deg"], 2), "yaw_error_deg": round(yaw_err, 2),
                      "success": bool(p["success"])},
            "events": events, "error": error, "hint": hint, "text": text,
        }
        self.prev = {k: p[k] for k in ("grasped", "peg_block_contacts", "success")}
        self.prev["peg_bottom"] = p["peg_bottom"]
        return rec
