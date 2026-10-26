"""Cube tab for world_view: the cube's pose, a goal, and whether the cube
got there.

    python calibration/world_view.py --from-robot --arms right --cube

Draws, in the robot world frame `base`:

  * the cube -- green when measured on the table, amber when held
  * a GOAL cube (magenta wireframe) you place with the gizmo, the numbers,
    or "goal = cube (+ lift)"
  * the error between the two: position only (ManiSkill's goal_site /
    goal_region targets, e.g. PickCube's 25 mm) or full pose (StackCube-
    style targets).  Rotation error takes the box's own symmetry out -- a
    cube turned 90 degrees about its vertical axis IS the same cube
  * the TCP -> cube offset for each arm, i.e. how far the fingers are from
    a grasp

Where the cube's pose comes from depends on whether it is held:

  ON THE TABLE   the scene-camera tracker (reconstruction/cube_pose_live.py:
                 HSV silhouettes, box fit, top-face yaw).  It fits a box
                 RESTING UPRIGHT -- x, y, yaw, centre height fixed by
                 construction -- so it says nothing about a cube in the air.
  HELD           the grasp, carried by forward kinematics.  The wrist camera
                 decides "held": with the cube between the fingers it sits
                 at a fixed place in the wrist image, so enough cube-coloured
                 pixels in that region (`wrist ROI`) while the gripper is
                 closed past a threshold means held.  At the moment of grasp
                 the last trusted table measurement and the TCP pose give
                     T_tcp_cube = inv(T_base_tcp) @ T_base_cube
                 and while held the cube is T_base_tcp @ T_tcp_cube -- a full
                 6-dof pose, which is what lifted and tilted goals need.  It
                 assumes the cube does not slip after the grasp; a large slip
                 shows up as the wrist blob shrinking.  None of this needs
                 the wrist camera's mount calibrated.

An unanchored rig is refused rather than drawn: the tracker's numbers are
in the camera frame until `scene_extrinsics.py anchor` + `write` have been
run, and drawing them in the robot's world would put the cube in the wrong
place with nothing to say so.  The tab explains what to run instead.

The table plane comes from a board-origin file (pose_live_test.py: lay the
board flat, press o).  It stays valid only while the table has not moved
relative to the cameras.
"""

from __future__ import annotations

import itertools
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np

HERE = Path(__file__).resolve().parent
SCRIPTS_DIR = HERE.parent / "data_collection"
for _p in (str(HERE), str(SCRIPTS_DIR), str(HERE.parent / "reconstruction")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from common import (DATA_ROOT, invert_T, load_json,  # noqa: E402
                    matrix_to_quat_wxyz, matrix_to_rpy, quat_wxyz_to_matrix,
                    rpy_to_matrix)

SCENE = ("top_scene", "low_scene")    # top first: yaw is read from its view
WRIST = {"right": "right_wrist", "left": "left_wrist"}
MEASURED_COLOR = (60, 220, 90)
HELD_COLOR = (255, 200, 40)
GOAL_COLOR = (230, 60, 230)

## A fit worse than this, or a top face with no dominant edge direction,
## is drawn but not trusted for the reached check (same thresholds
## cube_pose_live.py colours its readout by).
MAX_RMS_PX = 2.0
MIN_COHERENCE = 0.3
## The measurement is held for this long after the cube was last seen, so
## one dropped frame does not blank the display.
STALE_S = 1.0
## At grasp, the table measurement used for T_tcp_cube must be at most this
## old -- the fingers hide the cube while they close.
LATCH_S = 5.0
## "held" must agree for this many consecutive viewer ticks before it
## switches, either way, so a flicker in the wrist mask does not drop the
## grasp.
HELD_DEBOUNCE = 3
## The cube and goal, published for other viewers (debug/capsule_gate_view.py
## draws them beside the collision capsules).  Only one process can open the
## cameras, so the tracker stays here and the others read this file.
LIVE_STATE = DATA_ROOT / "live" / "cube_state.json"


def write_live_state(cur: Optional[Dict[str, Any]], goal: Optional[np.ndarray],
                     size, path: Path = LIVE_STATE) -> None:
    """Atomic write, so a reader never sees half a file."""
    import json
    import os
    doc = {"t": time.time(), "frame": "base", "size_m": list(size),
           "cube": None if cur is None else {
               "T_base_cube": cur["T_base_cube"].tolist(),
               "source": cur["source"], "trusted": bool(cur["trusted"])},
           "goal": None if goal is None else {"T_base_goal": goal.tolist()}}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc))
    os.replace(tmp, path)


def latest_origin() -> Optional[Path]:
    """Newest origin.json written by pose_live_test.py."""
    hits = sorted((DATA_ROOT / "measurements").glob("*/origin.json"),
                  key=lambda p: p.stat().st_mtime)
    return hits[-1] if hits else None


def symmetry_rotations(size: Sequence[float]) -> list:
    """Rotations that map a W x D x H box onto itself.

    The 24 rotations of a cube are the signed permutation matrices with
    det +1; the ones that also map each side length onto an equal one
    are the box's symmetries (8 for a square-based box, 24 for a cube)."""
    dims = np.asarray(size, float)
    out = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1.0, -1.0), repeat=3):
            S = np.zeros((3, 3))
            for row, (col, s) in enumerate(zip(perm, signs)):
                S[row, col] = s
            if np.linalg.det(S) > 0 and np.allclose(np.abs(S) @ dims, dims,
                                                    atol=1e-4):
                out.append(S)
    return out


def rotation_error_deg(R_a: np.ndarray, R_b: np.ndarray, sym) -> float:
    """Smallest angle between R_a and R_b over the object's symmetries."""
    best = np.pi
    for S in sym:
        c = (np.trace(R_a.T @ R_b @ S) - 1.0) / 2.0
        best = min(best, float(np.arccos(np.clip(c, -1.0, 1.0))))
    return float(np.degrees(best))


def _T(R: np.ndarray, p: Sequence[float]) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = p
    return T


def _rz(yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


class CubeTracker:
    """The scene-camera cube tracker, running in its own thread.

    Fits an upright box resting on the table (reconstruction/cube_pose_live
    .fit_cube) in whatever frame `rig` is in; `T_ref_table` is the table
    (board-origin) frame in that same frame, so this works both anchored
    (ref = base) and not (ref = the top camera).  Used by the Cube tab and
    by the Measure tab's tracked-cube overlay.

    Off the GUI thread: a fit takes long enough (tens to hundreds of ms)
    that running it in world_view's loop would stall the STOP button."""

    def __init__(self, rig, T_ref_table: np.ndarray, grid: Dict[str, Any],
                 workers: Dict[str, Any], size, hues, sat_min: int,
                 val_min: int, roi_margin: float = 3.0, paused=None):
        self.rig, self.T_rt, self.grid = rig, T_ref_table, grid
        self.workers = workers
        self.size = tuple(float(v) for v in size)
        self.hues, self.sat_min, self.val_min = hues, sat_min, val_min
        self.roi_margin = roi_margin
        self.period = (np.pi / 2 if abs(self.size[0] - self.size[1]) < 1e-4
                       else np.pi)
        self.paused = paused or (lambda: False)
        self.status = "starting"
        self._lock = threading.Lock()
        self._latest: Optional[Dict[str, Any]] = None
        self._last_trusted: Optional[Dict[str, Any]] = None
        self._rois: Dict[str, np.ndarray] = {}
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def latest(self) -> Optional[Dict[str, Any]]:
        """Newest fit, or None when the cube has not been seen recently."""
        with self._lock:
            m = self._latest
        if m is None or time.time() - m["t"] > STALE_S:
            return None
        return m

    def last_trusted(self) -> Optional[Dict[str, Any]]:
        with self._lock:
            return self._last_trusted

    def stop(self) -> None:
        ## Wait for a fit in progress: a daemon thread still inside OpenCV
        ## when the interpreter exits aborts the process ("terminate called
        ## without an active exception").
        self._running = False
        self._thread.join(timeout=3.0)

    def _loop(self) -> None:
        import cv2
        from cube_pose_live import board_roi, fit_cube

        init = None
        while self._running:
            if self.paused():
                init = None
                time.sleep(0.1)
                continue
            recs = {n: self.workers[n].snapshot() for n in SCENE}
            if any(r is None or r.image is None for r in recs.values()):
                time.sleep(0.05)
                continue
            imgs = {n: cv2.cvtColor(recs[n].image, cv2.COLOR_RGB2BGR)
                    for n in SCENE}
            try:
                for n in SCENE:
                    if n not in self._rois:
                        self._rois[n] = board_roi(
                            self.rig[n], self.T_rt, self.grid,
                            self.roi_margin, self.size[2] * 2,
                            imgs[n].shape)
                obs, r = fit_cube(self.rig, self.T_rt, imgs, self._rois,
                                  self.size, self.hues, self.sat_min,
                                  self.val_min, self.period, init)
            except Exception as e:  # noqa: BLE001
                self.status = f"tracker error: {type(e).__name__}: {e}"
                init = None
                time.sleep(0.2)
                continue
            if r is None:
                missing = [n for n in SCENE if n not in obs]
                self.status = f"no cube in {', '.join(missing)}"
                init = None
                continue
            init = [r["x_free"], r["y_free"], r["yaw_silhouette"]]
            T_table_cube = _T(_rz(r["yaw"]), (r["x"], r["y"], r["z_centre"]))
            rms = max(r["rms_px"].values())
            m = {"t": time.time(), "fit": r,
                 "T_ref_cube": self.T_rt @ T_table_cube,
                 "rms_px": rms,
                 "trusted": (rms <= MAX_RMS_PX
                             and r["coherence"] >= MIN_COHERENCE)}
            with self._lock:
                self._latest = m
                if m["trusted"]:
                    self._last_trusted = m
            self.status = "ok"


class CubePanel:
    def __init__(self, server, tab, rig, T_base_board: np.ndarray,
                 grid: Dict[str, Any], origin_path: Path,
                 workers: Dict[str, Any], size, hues, sat_min: int,
                 val_min: int, arm: str = "right", roi_margin: float = 3.0):
        self.server = server
        self.rig = rig
        self.T_bb = T_base_board
        self.grid = grid
        self.workers = workers
        self.size = tuple(float(v) for v in size)
        self.hues, self.sat_min, self.val_min = hues, sat_min, val_min
        self.roi_margin = roi_margin
        self.period = (np.pi / 2 if abs(self.size[0] - self.size[1]) < 1e-4
                       else np.pi)
        self.sym = symmetry_rotations(self.size)
        self.arm = arm
        self.wrist = WRIST[arm] if WRIST.get(arm) in workers else None

        self._goal_set = False
        ## Grasp state, touched only from update() (world_view's loop).
        self.held = False
        self._held_votes = 0
        self.T_tcp_cube: Optional[np.ndarray] = None
        self._grasp_note = ""

        ## Table "up" as the board sees it, against the world's +z.  After
        ## anchoring these should agree to within a degree or so; a large
        ## angle means the origin file and the anchor disagree.
        up = T_base_board[:3, 2]
        tilt = float(np.degrees(np.arccos(np.clip(up[2], -1.0, 1.0))))
        self.table_z = float(T_base_board[2, 3])

        # ---------------- scene ---------------- #
        dims = self.size
        self.measured = server.scene.add_box(
            "/cube/measured", color=MEASURED_COLOR, dimensions=dims,
            wireframe=True, visible=False)
        server.scene.add_frame("/cube/measured/axes", axes_length=0.04,
                               axes_radius=0.002, origin_radius=0.004)
        self.held_box = server.scene.add_box(
            "/cube/held", color=HELD_COLOR, dimensions=dims,
            wireframe=True, visible=False)
        server.scene.add_frame("/cube/held/axes", axes_length=0.04,
                               axes_radius=0.002, origin_radius=0.004)
        self.goal = server.scene.add_transform_controls(
            "/cube/goal", scale=0.12, visible=False)
        ## Child of the gizmo, so it follows a drag with no update code.
        server.scene.add_box("/cube/goal/box", color=GOAL_COLOR,
                             dimensions=dims, wireframe=True)

        # ---------------- GUI ---------------- #
        with tab:
            server.gui.add_markdown(
                f"Tracker: `{dims[0]*1e3:.1f} x {dims[1]*1e3:.1f} x "
                f"{dims[2]*1e3:.1f}` mm box, hue {list(hues)}, "
                f"S ≥ {sat_min}, V ≥ {val_min}.  \n"
                f"Table plane: `{origin_path.parent.name}/{origin_path.name}`"
                f" — z = {self.table_z*1e3:+.1f} mm in `base`, tilted "
                f"{tilt:.2f}° from world up"
                + ("  \n⚠ **more than 2° — the origin file and the anchor "
                   "disagree; re-take the origin.**" if tilt > 2.0 else "")
                + "\n\n_Green = measured on the table. Amber = held "
                  "(grasp + FK). Magenta = goal._")
            self.track = server.gui.add_checkbox("tracking", True)
            self.measured_md = server.gui.add_markdown("_waiting for cameras_")

            with server.gui.add_folder(f"Grasp ({arm} wrist camera)"):
                if self.wrist is None:
                    server.gui.add_markdown(
                        f"_`{WRIST.get(arm)}` is not streaming, so a held "
                        f"cube cannot be detected. Relaunch with `--cube` "
                        f"(it opens the wrist camera too)._")
                else:
                    self.wrist_img = server.gui.add_image(
                        np.zeros((240, 320, 3), np.uint8),
                        label=f"{self.wrist}: ROI box, cube mask magenta",
                        format="jpeg", jpeg_quality=60)
                    self.roi_x = server.gui.add_multi_slider(
                        "ROI x (fraction)", min=0.0, max=1.0, step=0.01,
                        initial_value=(0.30, 0.70))
                    self.roi_y = server.gui.add_multi_slider(
                        "ROI y (fraction)", min=0.0, max=1.0, step=0.01,
                        initial_value=(0.40, 0.95))
                    self.fill_min = server.gui.add_slider(
                        "min cube fill of ROI", min=0.02, max=0.8,
                        step=0.01, initial_value=0.15)
                    self.aperture_max = server.gui.add_slider(
                        "held only below aperture", min=0.1, max=1.0,
                        step=0.01, initial_value=0.75)
                self.grasp_md = server.gui.add_markdown("")
                release = server.gui.add_button("forget grasp")

            server.gui.add_markdown("---\n**Goal pose** (`base`, mm / deg)")
            self.lift = server.gui.add_slider("lift (mm)", min=0.0,
                                              max=300.0, step=5.0,
                                              initial_value=100.0)
            goal_here = server.gui.add_button("goal = cube")
            goal_lift = server.gui.add_button("goal = cube + lift")
            self.goal_pos = server.gui.add_vector3(
                "xyz (mm)", initial_value=(0.0, 0.0, 0.0), step=1.0)
            self.goal_rpy = server.gui.add_vector3(
                "rpy (deg)", initial_value=(0.0, 0.0, 0.0), step=1.0)
            goal_apply = server.gui.add_button("set goal from numbers")
            self.goal_md = server.gui.add_markdown(
                "_no goal yet — use a button above, or type numbers and "
                "set; then drag the gizmo_")

            server.gui.add_markdown("---\n**Reached?**")
            self.compare = server.gui.add_dropdown(
                "compare", ("position only", "full pose"),
                initial_value="position only")
            self.pos_tol = server.gui.add_slider(
                "position tol (mm)", min=1.0, max=50.0, step=1.0,
                initial_value=25.0)
            self.rot_tol = server.gui.add_slider(
                "rotation tol (deg)", min=1.0, max=45.0, step=1.0,
                initial_value=10.0)
            self.check_md = server.gui.add_markdown("")

            server.gui.add_markdown("---\n**TCP → cube centre** (`base`, mm)")
            self.tcp_md = server.gui.add_markdown("")

        @release.on_click
        def _(_) -> None:
            self.held, self._held_votes = False, 0
            self.T_tcp_cube = None
            self._grasp_note = "grasp forgotten by hand"

        @goal_here.on_click
        def _(_) -> None:
            self._goal_from_cube(0.0)

        @goal_lift.on_click
        def _(_) -> None:
            self._goal_from_cube(self.lift.value * 1e-3)

        @goal_apply.on_click
        def _(_) -> None:
            p = np.asarray(self.goal_pos.value, float) * 1e-3
            R = rpy_to_matrix(np.radians(self.goal_rpy.value))
            self._set_goal(_T(R, p), sync_numbers=False)

        @self.goal.on_update
        def _(_) -> None:
            self._sync_numbers()

        self._current: Optional[Dict[str, Any]] = None
        ## While held, the cube is in the air: an upright-on-the-table fit of
        ## it would be wrong, so the tracker rests.
        self.tracker = CubeTracker(
            rig, T_base_board, grid, workers, self.size, hues, sat_min,
            val_min, roi_margin,
            paused=lambda: not self.track.value or self.held)

    # ------------------------------------------------------------- #
    def _goal_from_cube(self, lift: float) -> None:
        c = self._current
        if c is None:
            self.goal_md.content = "**no current cube pose**"
            return
        T = c["T_base_cube"].copy()
        T[2, 3] += lift
        self._set_goal(T)

    def _set_goal(self, T: np.ndarray, sync_numbers: bool = True) -> None:
        self.goal.position = tuple(T[:3, 3])
        self.goal.wxyz = tuple(matrix_to_quat_wxyz(T[:3, :3]))
        self.goal.visible = True
        self._goal_set = True
        if sync_numbers:
            self._sync_numbers()

    def _sync_numbers(self) -> None:
        T = self.goal_T()
        if T is None:
            return
        self.goal_pos.value = tuple(float(v) for v in T[:3, 3] * 1e3)
        self.goal_rpy.value = tuple(
            float(v) for v in np.degrees(matrix_to_rpy(T[:3, :3])))

    def goal_T(self) -> Optional[np.ndarray]:
        if not self._goal_set:
            return None
        return _T(quat_wxyz_to_matrix(self.goal.wxyz), self.goal.position)

    def table_measurement(self) -> Optional[Dict[str, Any]]:
        m = self.tracker.latest()
        return None if m is None else dict(m, T_base_cube=m["T_ref_cube"])

    # ------------------------------------------------------------- #
    def _wrist_fill(self) -> Optional[float]:
        """Fraction of the wrist ROI that is cube-coloured; also refreshes
        the wrist preview.  None when there is no wrist image."""
        if self.wrist is None:
            return None
        import cv2
        from cube_pose_live import colour_mask

        rec = self.workers[self.wrist].snapshot()
        if rec is None or rec.image is None:
            return None
        rgb = rec.image
        h, w = rgb.shape[:2]
        x0, x1 = (int(v * w) for v in self.roi_x.value)
        y0, y1 = (int(v * h) for v in self.roi_y.value)
        mask = colour_mask(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), self.hues,
                           self.sat_min, self.val_min)
        roi = mask[y0:y1, x0:x1]
        fill = float(roi.mean()) if roi.size else 0.0

        view = rgb.copy()
        view[mask > 0] = (255, 0, 255)
        cv2.rectangle(view, (x0, y0), (x1 - 1, y1 - 1),
                      (255, 200, 40) if self.held else (255, 255, 255), 2)
        self.wrist_img.image = cv2.resize(view, (320, 240))
        return fill

    def _update_grasp(self, T_tcp: Optional[np.ndarray],
                      aperture: Optional[float]) -> None:
        fill = self._wrist_fill()
        if fill is None or aperture is None or T_tcp is None:
            vote = False
            why = ("no wrist image" if fill is None else
                   "no gripper reading" if aperture is None else "no TCP")
        else:
            vote = (fill >= self.fill_min.value
                    and aperture <= self.aperture_max.value)
            why = (f"ROI fill {fill:.2f} (≥ {self.fill_min.value:.2f}), "
                   f"aperture {aperture:.2f} (≤ "
                   f"{self.aperture_max.value:.2f})")

        ## Debounce: count consecutive ticks that disagree with the state.
        self._held_votes = self._held_votes + 1 if vote != self.held else 0
        if self._held_votes >= HELD_DEBOUNCE:
            self._held_votes = 0
            if vote:
                m = self.tracker.last_trusted()
                if m is None or time.time() - m["t"] > LATCH_S:
                    self._grasp_note = (
                        "⚠ grasp detected, but there was no trusted table "
                        f"measurement in the last {LATCH_S:.0f} s — the "
                        "cube's pose in the hand is unknown. Put it down, "
                        "let the tracker see it, and grasp again.")
                else:
                    self.held = True
                    self.T_tcp_cube = invert_T(T_tcp) @ m["T_ref_cube"]
                    d = self.T_tcp_cube[:3, 3] * 1e3
                    self._grasp_note = (
                        f"grasp latched from a measurement "
                        f"{time.time() - m['t']:.1f} s old; cube centre in "
                        f"the TCP frame `[{d[0]:+.1f}, {d[1]:+.1f}, "
                        f"{d[2]:+.1f}]` mm")
            else:
                self.held = False
                self.T_tcp_cube = None
                self._grasp_note = "released"

        state = ("**HELD**" if self.held else "not held")
        self.grasp_md.content = (f"{state} — {why}\n\n{self._grasp_note}")

    def update(self, tcp_poses: Dict[str, np.ndarray],
               apertures: Dict[str, Optional[float]]) -> None:
        """Called from world_view's loop with each arm's T_base_tcp and
        gripper aperture (0 closed .. 1 fully open)."""
        T_tcp = tcp_poses.get(self.arm)
        self._update_grasp(T_tcp, apertures.get(self.arm))

        cur = None
        if self.held and self.T_tcp_cube is not None and T_tcp is not None:
            cur = {"T_base_cube": T_tcp @ self.T_tcp_cube, "source": "held",
                   "trusted": True}
        else:
            m = self.table_measurement()
            if m is not None:
                cur = dict(m, source="table")
        self._current = cur

        self.measured.visible = cur is not None and cur["source"] == "table"
        self.held_box.visible = cur is not None and cur["source"] == "held"
        if cur is None:
            self.measured_md.content = (
                "_tracking off_" if not self.track.value
                else f"**no cube pose** — {self.tracker.status}")
        else:
            T = cur["T_base_cube"]
            box = self.measured if cur["source"] == "table" else self.held_box
            box.position = tuple(T[:3, 3])
            box.wxyz = tuple(matrix_to_quat_wxyz(T[:3, :3]))
            self.measured_md.content = self._cube_md(cur)

        G = self.goal_T()
        if G is not None:
            g = G[:3, 3] * 1e3
            rpy = np.degrees(matrix_to_rpy(G[:3, :3]))
            q = matrix_to_quat_wxyz(G[:3, :3])
            self.goal_md.content = (
                f"goal centre `[{g[0]:+.1f}, {g[1]:+.1f}, {g[2]:+.1f}]` mm, "
                f"rpy `[{rpy[0]:+.1f}, {rpy[1]:+.1f}, {rpy[2]:+.1f}]`°  \n"
                f"quat wxyz `[{q[0]:+.4f}, {q[1]:+.4f}, {q[2]:+.4f}, "
                f"{q[3]:+.4f}]`  \n"
                f"{(G[2, 3] - self.table_z) * 1e3:.1f} mm above the table")
        self.check_md.content = self._check_md(cur, G)
        write_live_state(cur, G, self.size)

        lines = ["| arm | dx | dy | dz | ‖·‖ |", "|---|---|---|---|---|"]
        for arm, T in tcp_poses.items():
            if cur is None:
                lines.append(f"| {arm} | – | – | – | – |")
                continue
            d = (cur["T_base_cube"][:3, 3] - T[:3, 3]) * 1e3
            lines.append(f"| {arm} | {d[0]:+.1f} | {d[1]:+.1f} | "
                         f"{d[2]:+.1f} | {np.linalg.norm(d):.1f} |")
        self.tcp_md.content = "\n".join(lines)

    def _cube_md(self, cur) -> str:
        T = cur["T_base_cube"]
        p = T[:3, 3] * 1e3
        rpy = np.degrees(matrix_to_rpy(T[:3, :3]))
        q = matrix_to_quat_wxyz(T[:3, :3])
        head = (f"| | x | y | z |\n|---|---|---|---|\n"
                f"| **centre (mm)** | {p[0]:+.1f} | {p[1]:+.1f} | "
                f"{p[2]:+.1f} |\n"
                f"| **rpy (deg)** | {rpy[0]:+.1f} | {rpy[1]:+.1f} | "
                f"{rpy[2]:+.1f} |\n\n"
                f"quat wxyz `[{q[0]:+.4f}, {q[1]:+.4f}, {q[2]:+.4f}, "
                f"{q[3]:+.4f}]`  \n")
        if cur["source"] == "held":
            return head + ("source: **held** — grasp transform carried by "
                           "FK; assumes no slip since the grasp")
        r = cur["fit"]
        return head + (
            f"source: **table tracker** — yaw {np.degrees(r['yaw']):+.1f}° "
            f"(±{np.degrees(self.period/2):.0f}°, edge coherence "
            f"{r['coherence']:.2f}), fit {cur['rms_px']:.2f} px — "
            + ("**trusted**" if cur["trusted"] else
               f"⚠ **not trusted** (needs ≤ {MAX_RMS_PX} px and "
               f"coherence ≥ {MIN_COHERENCE})"))

    def _check_md(self, cur, G) -> str:
        if G is None:
            return "_set a goal first_"
        if cur is None:
            return "**no current cube pose**"
        T = cur["T_base_cube"]
        dp = (T[:3, 3] - G[:3, 3]) * 1e3
        e_pos = float(np.linalg.norm(dp))
        full = self.compare.value == "full pose"
        e_rot = rotation_error_deg(G[:3, :3], T[:3, :3], self.sym)
        ok = e_pos <= self.pos_tol.value and (
            not full or e_rot <= self.rot_tol.value)
        verdict = ("✅ **REACHED**" if ok and cur["trusted"] else
                   "⚠ **within tolerance, but the fit is not trusted**"
                   if ok else "❌ **not reached**")
        rows = [f"| position | {e_pos:.1f} mm "
                f"`[{dp[0]:+.1f}, {dp[1]:+.1f}, {dp[2]:+.1f}]` | "
                f"{self.pos_tol.value:.0f} mm |"]
        rows.append(f"| rotation | {e_rot:.1f}° (modulo the box's "
                    f"{len(self.sym)} symmetries) | "
                    + (f"{self.rot_tol.value:.0f}° |" if full
                       else "not checked |"))
        return (f"{verdict} — cube pose from the **{cur['source']}**\n\n"
                "| | error | tol |\n|---|---|---|\n" + "\n".join(rows))

    def stop(self) -> None:
        self.tracker.stop()


## ------------------------------------------------------------------ ##
## Entry point used by world_view.py
## ------------------------------------------------------------------ ##

def attach(server, tabs, workers: Dict[str, Any], origin_file=None,
           size=(0.0315, 0.0315, 0.040), obj: str = "cube",
           arm: str = "right") -> Optional[CubePanel]:
    """Add the Cube tab.  Returns None (with the reason in the tab) when
    the cube cannot be placed in the world -- that must not stop
    world_view from starting."""
    tab = tabs.add_tab("Cube")

    def refuse(title: str, body: str) -> None:
        with tab:
            server.gui.add_markdown(f"### {title}\n\n{body}")
        print(f"  cube: {title}")

    missing = [n for n in SCENE if n not in workers]
    if missing:
        refuse("No scene cameras",
               f"`{', '.join(missing)}` not streaming. Relaunch with "
               f"`--cube` (it opens `top_scene low_scene` by default).")
        return None
    try:
        from rig import load_rig
        rig = load_rig(list(SCENE), frame="base", prefer_intrinsics="factory")
    except Exception as e:  # noqa: BLE001
        refuse("Rig not anchored to the robot",
               "The cameras' poses are only known relative to each other, "
               "so the cube cannot be drawn in the robot's world yet.\n\n"
               f"```\n{str(e).splitlines()[0]}\n```\n\n"
               "Record correspondences in the Measure tab, then:\n\n"
               "```\npython calibration/scene_extrinsics.py anchor "
               "--points <correspondences.json>\n"
               "python calibration/scene_extrinsics.py write "
               "--stereo <stereo.json> --anchor <anchor.json>\n```")
        return None

    path = Path(origin_file) if origin_file else latest_origin()
    if path is None or not path.exists():
        refuse("No table origin",
               "Lay the board flat on the table and run "
               "`reconstruction/pose_live_test.py` (press `o`), or pass "
               "`--cube-origin <origin.json>`.")
        return None
    origin = load_json(path)
    if origin.get("ref_frame") != SCENE[0]:
        refuse("Table origin in an unexpected frame",
               f"`{path}` is in `{origin.get('ref_frame')}`; expected "
               f"`{SCENE[0]}`.")
        return None
    ## origin.json is in the top camera's optical frame, and the anchored
    ## rig gives that camera's pose in base.
    T_base_board = rig[SCENE[0]].T_ref_cam @ np.asarray(
        origin["T_ref_board_row_major"], float)

    from shape_sorter import CLASSES, SAT_MIN, VAL_MIN
    return CubePanel(server, tab, rig, T_base_board, origin["grid"], path,
                     workers, size, CLASSES[obj]["hue"], SAT_MIN, VAL_MIN,
                     arm=arm)
