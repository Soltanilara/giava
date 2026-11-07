"""When would an operator grab the controller?  An oracle for sim DAgger.

On the real rig the intervener is a person watching the policy and gripping
the controller when it is about to go wrong.  In sim the expert can take
over (PegExpert.takeover), and this decides WHEN, from ground truth.  Each
trigger is something a person would actually react to, with the threshold
written down so the intervention data has a definition:

  dropped     the peg was lifted, and now it is out of the fingers and not
              in the hole
  misaligned  holding the peg, its bottom within 12 mm above the hole top,
              and off-centre by more than half the clearance + 1.5 mm:
              it is about to land on the edge
  stuck       the peg is pressing on the block top outside the hole for
              0.5 s
  stalled     no new stage (tasks/peg_insertion.STAGES) for `stall_s`
  fallen      the peg is lying on its side: nothing scripted recovers
              this, so the episode ends there (a failure, not a takeover)

Thresholds are dataclass fields: the study can sweep them ("how early does
the intervener step in") without touching the code.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np


@dataclass
class Supervisor:
    task: object
    misalign_height_m: float = 0.012
    misalign_margin_m: float = 0.0015
    stuck_s: float = 0.5
    stall_s: float = 8.0
    triggers: tuple = ("dropped", "misaligned", "stuck", "stalled", "fallen")

    def reset(self):
        self._stuck_ticks = 0
        self._last_stage = "none"
        self._last_progress_tick = 0

    def handoff(self, tick: int):
        """Control changed hands: restart the stall and stuck clocks, so the
        new controller gets its own `stall_s` before being judged."""
        self._last_progress_tick = tick
        self._stuck_ticks = 0

    def check(self, P: Dict, tick: int, stage: str, dt: float) -> Optional[str]:
        """The reason to intervene at this tick, or None."""
        if stage != self._last_stage:
            self._last_stage, self._last_progress_tick = stage, tick
        if P["success"]:
            self._stuck_ticks = 0
            return None
        xy = float(np.linalg.norm(P["peg_hole_xy_m"]))
        above = float(P["peg_bottom"][2] - P["hole_pos"][2])
        stuck_now = (P["peg_block_contacts"] > 0 and P["insert_depth_m"] < 0.004
                     and xy > self.task.clearance / 2 + 0.001)
        self._stuck_ticks = self._stuck_ticks + 1 if stuck_now else 0
        ## insert_depth is hole-top height minus peg-bottom height, so a peg
        ## lying on the table far away reads ~40 mm "deep": in the hole only
        ## counts over the hole
        in_hole = P["insert_depth_m"] > 0.003 and xy < 0.01
        reasons = {
            "fallen": P["peg_fallen"],
            "dropped": stage in ("lifted", "over_hole", "entered") and not P["grasped"] and not in_hole,
            "misaligned": (P["grasped"] and 0.0 < above < self.misalign_height_m
                           and xy > self.task.clearance / 2 + self.misalign_margin_m),
            "stuck": self._stuck_ticks * dt >= self.stuck_s,
            "stalled": (tick - self._last_progress_tick) * dt >= self.stall_s,
        }
        for r in self.triggers:
            if reasons[r]:
                return r
        return None
