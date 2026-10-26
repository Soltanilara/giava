"""6-dof cube track over a recorded episode: on the table, grasped, in the air.

    python reconstruction/cube_track_6dof.py \
        --session data_collection/dataset/lerobot/active_vision_data_collection/<run> \
        --episodes 0 1 2 --every 2

Uses what the recording already has -- top_scene and low_scene video, the
right wrist camera, and the measured joints -- plus the cube's known size
and colour (the same HSV rule as cube_pose_live.py):

    ACQUIRE   the cube resting on the table: the 3-dof upright fit
              (cube_pose_live.fit_cube), the same one the live viewers use.
    TRACK     every frame after that: a 6-dof silhouette fit in both scene
              cameras (box_fit.fit_box_6dof), started from the previous
              frame's pose.  It tolerates the gripper hiding part of the
              cube; it does not tolerate the cube leaving both views.
    HELD      the gripper closed but STOPPED by something: it reads ~-0.72
              on the cube every grasp, against ~-1.5 shut on nothing.  (The
              wrist image is not used for this: how big the cube looks there
              varied 20x between grasps.)  With the
              rig anchored to the robot, the grasp is latched from the last
              trusted pose (T_tcp_cube) and the gripper-carried pose
              T_base_tcp @ T_tcp_cube becomes a prior for the fit -- that is
              what keeps the track through the frames where the gripper
              covers most of the cube.  Unanchored, the camera frame and the
              robot frame are unrelated, so the prior is skipped and the
              result says so.

Poses are written in the TABLE frame (the board-origin file: z up, table at
z = 0), and also in `base` when the rig is anchored.  Per episode it writes
`track.jsonl` (one line per processed frame) and `overlay.mp4` (top | low |
wrist, the fitted box in green when trusted, orange when not), so the fit
can be checked by eye frame by frame.

The wrist camera is NOT used geometrically: its mount is not calibrated
(calibration/ee_camera_transforms.json has no entry), so it can say "the
cube is in the hand" but not where.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np

_HERE = Path(__file__).resolve().parent
for _p in (str(_HERE), str(_HERE.parent / "calibration"),
           str(_HERE.parent / "data_collection")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import box_fit as BF  # noqa: E402

SCENE = ("top_scene", "low_scene")
WRIST = "right_wrist"
ARM_JOINTS = ("right_waist", "right_shoulder", "right_elbow",
              "right_forearm_roll", "right_wrist_angle", "right_wrist_rotate")
GRIPPER_IDX = 6                 # observation.state: right_gripper
GRIPPER_CLOSED = -0.3           # driver rad; open reads ~0, on the cube ~-0.72
GRIPPER_EMPTY = -1.2            # ...and shut on nothing ~-1.5 (gripper.py)
MOTION_PRIOR = (5.0, 8.0)       # deg, mm per processed frame, one-camera fits
TRUST_OUTSIDE_PX = 2.0          # 6-dof fit: cube colour outside the model
ACQUIRE_RMS_PX = 3.5            # 3-dof upright fit good enough to start from
## Moving (arm-mounted) cameras.  Their pixels span very different sizes on
## the cube than the scene cameras', so their trust test is in millimetres:
## 4.5 mm is what the 2 px scene rule allows at the scene cameras' ~0.9 m.
TRUST_OUTSIDE_MM = 4.5
MOVING_MIN_AREA = 150           # px; close up, the cube is large or absent
VISIBILITY_FLOOR = 0.25         # weight of a view seeing little of the cube
## A cube that is not held rests on a face.  Without this the 6-dof fit
## matched partial / slightly inconsistent silhouettes by tilting a resting
## cube by tens of degrees.  Applied when not held and within RESTING_BAND_M
## of resting height; (mm, deg) count as one pixel of silhouette error.
RESTING_SIGMA = (2.0, 3.0)
RESTING_BAND_M = 0.012
## Close up, the cube sits in the gripper's shadow: in the wrist view its
## brightness has a median of ~48 (episode 0, at the grasp), under the scene
## cameras' V >= 60, so only ~13% of it passed.  Hue and saturation still
## separate it from the wood and the black fingers.
MOVING_VAL_MIN = 25


## ------------------------------------------------------------------ ##
## Reading a LeRobot v3 session
## ------------------------------------------------------------------ ##

class Session:
    """Rows and video of one recorded session, episode by episode."""

    def __init__(self, root: Path):
        import pandas as pd
        self.root = Path(root)
        self.info = json.loads((self.root / "meta/info.json").read_text())
        self.fps = int(self.info["fps"])
        self.rows = pd.concat(
            [pd.read_parquet(p) for p in
             sorted((self.root / "data").glob("*/*.parquet"))],
            ignore_index=True)
        self.episodes = pd.concat(
            [pd.read_parquet(p) for p in
             sorted((self.root / "meta/episodes").glob("*/*.parquet"))],
            ignore_index=True).set_index("episode_index")

    def frames(self, ep: int, cams, every: int = 1
               ) -> Iterator[Tuple[int, Dict[str, np.ndarray]]]:
        """(dataset row index, {camera: RGB}) for every `every`-th frame.

        Video frames are located through the episode metadata
        (from_timestamp, file index), not assumed to equal the row index."""
        import av
        meta = self.episodes.loc[ep]
        lo, hi = int(meta["dataset_from_index"]), int(meta["dataset_to_index"])
        decoders = {}
        for cam in cams:
            key = f"videos/observation.images.{cam}"
            path = (self.root / f"videos/observation.images.{cam}" /
                    f"chunk-{int(meta[f'{key}/chunk_index']):03d}" /
                    f"file-{int(meta[f'{key}/file_index']):03d}.mp4")
            start = int(round(float(meta[f"{key}/from_timestamp"]) * self.fps))
            c = av.open(str(path))
            decoders[cam] = (start, c.decode(c.streams.video[0]))
        pos = {cam: 0 for cam in cams}

        def advance(cam, target):
            start, it = decoders[cam]
            img = None
            while pos[cam] <= start + target:
                f = next(it)
                if pos[cam] == start + target:
                    img = f.to_ndarray(format="rgb24")
                pos[cam] += 1
            return img

        for k in range(0, hi - lo, every):
            yield lo + k, {cam: advance(cam, k) for cam in cams}


## ------------------------------------------------------------------ ##
## The tracker
## ------------------------------------------------------------------ ##

class Tracker:
    def __init__(self, rig, T_ref_table, grid, size, hues, sat_min, val_min,
                 T_base_ref: Optional[np.ndarray] = None,
                 moving_cameras: Optional[Dict[str, Tuple[Any, np.ndarray]]] = None,
                 masker: Optional[Any] = None):
        """`moving_cameras`: {name: (intrinsics PinholeCamera, T_flange_cam)}
        for cameras riding on the arm (the wrist camera).  Each frame they are
        posed by FK x mount, so they need the rig anchored (T_base_ref) and the
        flange pose passed to step().  Without them the tracker is unchanged.
        `masker(camera, bgr) -> uint8 mask` replaces the colour rule (e.g. a
        learned segmenter); None keeps the colour rule."""
        from cube_pose_live import board_roi  # noqa: F401  (import check)
        self.rig = rig
        self.T_rt = T_ref_table
        self.T_tr = np.linalg.inv(T_ref_table)
        self.grid = grid
        self.size = tuple(size)
        self.hues, self.sat_min, self.val_min = hues, sat_min, val_min
        self.T_base_ref = T_base_ref
        self.period = (np.pi / 2 if abs(size[0] - size[1]) < 1e-4 else np.pi)
        self.T: Optional[np.ndarray] = None      # cube centre, ref frame
        self.T_tcp_cube: Optional[np.ndarray] = None
        self.held = False
        self._rois_table: Dict[str, np.ndarray] = {}
        self._rois_air: Dict[str, np.ndarray] = {}
        self._last_trusted: Optional[np.ndarray] = None
        self.moving = dict(moving_cameras or {})
        self.masker = masker
        ## Per view, this frame: (pixels passing the colour test, blob used by
        ## the fit or None) -- for debugging segmentation in overlays.
        self.debug_masks: Dict[str, Tuple[np.ndarray, Optional[np.ndarray]]] = {}

    # ------------------------------------------------------------- #
    def _observe(self, imgs_bgr, air: bool) -> Dict[str, BF.Observation]:
        """Largest cube-coloured blob per scene camera, inside the region
        above the board (taller once the cube can be in the air)."""
        from cube_pose_live import board_roi, colour_mask
        rois = self._rois_air if air else self._rois_table
        obs = {}
        for n in SCENE:
            if n not in rois:
                rois[n] = board_roi(self.rig[n], self.T_rt, self.grid, 3.0,
                                    0.45 if air else self.size[2] * 2,
                                    imgs_bgr[n].shape)
            m = (self.masker(n, imgs_bgr[n]) if self.masker else
                 colour_mask(imgs_bgr[n], self.hues, self.sat_min, self.val_min))
            o = BF.observe(m, rois[n], min_area=25)
            self.debug_masks[n] = ((m > 0) & (rois[n] > 0),
                                   None if o is None else o.mask > 0)
            if o is not None:
                obs[n] = o
        return obs

    def _acquire(self, imgs_bgr) -> Optional[Tuple[np.ndarray, Dict]]:
        """Upright on the table: the 3-dof fit, as a 6-dof start."""
        from cube_pose_live import fit_cube
        scene = {n: imgs_bgr[n] for n in SCENE}     # top first: yaw view
        _, r = fit_cube(self.rig, self.T_rt, scene, self._rois_table,
                        self.size, self.hues, self.sat_min, self.val_min,
                        self.period)
        if r is None or max(r["rms_px"].values()) > ACQUIRE_RMS_PX:
            return None
        c, s = np.cos(r["yaw"]), np.sin(r["yaw"])
        T_tc = np.eye(4)
        T_tc[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
        T_tc[:3, 3] = (r["x"], r["y"], r["z_centre"])
        return self.T_rt @ T_tc, r

    def _posed_moving(self, T_base_flange) -> Dict[str, Any]:
        """Arm-mounted cameras posed in the rig frame for this frame."""
        if not self.moving or T_base_flange is None or self.T_base_ref is None:
            return {}
        import dataclasses
        T_ref_flange = np.linalg.inv(self.T_base_ref) @ T_base_flange
        return {n: dataclasses.replace(cam, T_ref_cam=T_ref_flange @ X,
                                       ref_frame=getattr(self.rig, "ref_frame", "ref"))
                for n, (cam, X) in self.moving.items()}

    def _observe_moving(self, imgs_bgr, posed, T_pred) -> Dict[str, BF.Observation]:
        """Cube blob in each moving view, kept only near the predicted cube:
        a wide close-up view sees plenty of other things, and acquisition
        stays with the scene cameras."""
        from cube_pose_live import colour_mask
        obs = {}
        if T_pred is None:
            return obs
        for n, cam in posed.items():
            if n not in imgs_bgr:
                continue
            uv = cam.project_ref(BF.box_corners_T(T_pred, self.size))
            if not np.isfinite(uv).all():
                continue
            m = (self.masker(n, imgs_bgr[n]) if self.masker else
                 colour_mask(imgs_bgr[n], self.hues, self.sat_min,
                             min(self.val_min, MOVING_VAL_MIN)))
            o = BF.observe(m, None, min_area=MOVING_MIN_AREA)
            self.debug_masks[n] = (m > 0, None)
            if o is None:
                continue
            lo, hi = uv.min(axis=0), uv.max(axis=0)
            pad = max(40.0, 0.5 * float((hi - lo).max()))
            if np.any(o.centroid < lo - pad) or np.any(o.centroid > hi + pad):
                continue
            self.debug_masks[n] = (m > 0, o.mask > 0)
            obs[n] = o
        return obs

    def _silhouette(self, cam, T) -> Tuple[float, float]:
        """(predicted silhouette area inside the image, px per mm on the cube)."""
        import cv2
        uv = cam.project_ref(BF.box_corners_T(T, self.size))
        if not np.isfinite(uv).all():
            return 0.0, 0.0
        hull = cv2.convexHull(uv.astype(np.float32))
        frame = np.array([[0, 0], [cam.width, 0], [cam.width, cam.height],
                          [0, cam.height]], np.float32)
        inside, _ = cv2.intersectConvexConvex(hull, frame)
        px_per_mm = np.sqrt(cv2.contourArea(hull)) / (1e3 * float(np.mean(self.size)))
        return float(inside), float(px_per_mm)

    def _prior(self, T_base_tcp) -> Optional[np.ndarray]:
        if (self.T_base_ref is None or not self.held
                or self.T_tcp_cube is None or T_base_tcp is None):
            return None
        return np.linalg.inv(self.T_base_ref) @ T_base_tcp @ self.T_tcp_cube

    # ------------------------------------------------------------- #
    def step(self, imgs_rgb: Dict[str, np.ndarray], gripper: float,
             T_base_tcp: Optional[np.ndarray],
             T_base_flange: Optional[np.ndarray] = None) -> Dict[str, Any]:
        import cv2
        from cube_pose_live import colour_mask

        bgr = {n: cv2.cvtColor(imgs_rgb[n], cv2.COLOR_RGB2BGR)
               for n in imgs_rgb}
        self.debug_masks = {}
        self._T_scene, self._T_moving = None, {}
        wrist_px = (int(colour_mask(bgr[WRIST], self.hues, self.sat_min,
                                    self.val_min).sum())
                    if WRIST in bgr else 0)
        closed = bool(gripper < GRIPPER_CLOSED)
        held_now = bool(GRIPPER_EMPTY < gripper < GRIPPER_CLOSED)

        ## Latch the grasp the moment it starts, from the last trusted pose
        ## (the fingers hide the cube while they close).
        if held_now and not self.held:
            if (self.T_base_ref is not None and T_base_tcp is not None
                    and self._last_trusted is not None):
                self.T_tcp_cube = (np.linalg.inv(T_base_tcp) @ self.T_base_ref
                                   @ self._last_trusted)
        if not held_now:
            self.T_tcp_cube = None
        self.held = held_now

        out: Dict[str, Any] = {"gripper": float(gripper), "wrist_px": wrist_px,
                               "held": held_now}
        prior = self._prior(T_base_tcp)
        obs = self._observe(bgr, air=self.T is not None)
        scene_seen = len(obs)
        posed = self._posed_moving(T_base_flange)

        source = None
        if self.T is None and not closed and scene_seen == 2:
            a = self._acquire(bgr)
            if a is not None:
                self.T, r3 = a
                source = "acquired (table, 3-dof)"
        start = self.T if self.T is not None else prior
        obs.update(self._observe_moving(bgr, posed, start))
        out["seen_by"] = sorted(obs)
        cams = {n: self.rig[n] for n in SCENE}
        cams.update(posed)
        weights = {}
        if start is not None:
            for n, o in obs.items():
                area, _ = self._silhouette(cams[n], start)
                weights[n] = (float(np.clip(o.area / area, VISIBILITY_FLOOR, 1.0))
                              if area > 0 else VISIBILITY_FLOOR)
            ## Relative: the best-seen view keeps weight 1, so unoccluded views
            ## fit exactly as before and only a view seeing less pulls less.
            if weights:
                top = max(weights.values())
                weights = {n: max(VISIBILITY_FLOOR, w / top) for n, w in weights.items()}
            out["view_weights"] = {n: round(w, 3) for n, w in weights.items()}
        ## One camera cannot fix depth from a silhouette.  Without the
        ## gripper prior, the previous pose stands in as a motion prior so a
        ## short single-view stretch keeps the track -- marked untrusted.
        one_view = len(obs) == 1 and prior is None and self.T is not None
        resting = None
        if start is not None and (len(obs) >= 2 or prior is not None
                                  or one_view) and obs:
            resting = None
            if not held_now:
                n_up = self.T_rt[:3, 2]
                along = np.abs(start[:3, :3].T @ n_up)
                k = int(np.argmax(along))
                h = float((start[:3, 3] - self.T_rt[:3, 3]) @ n_up)
                if abs(h - self.size[k] / 2.0) < RESTING_BAND_M:
                    resting = (self.T_rt, *RESTING_SIGMA)
            out["resting_prior"] = resting is not None

            def fit(views):
                return BF.fit_box_6dof(
                    cams, {k: obs[k] for k in views}, self.size, start,
                    prior=prior if prior is not None else
                    (self.T if one_view else None),
                    prior_sigma=(3.0, 5.0) if prior is not None else MOTION_PRIOR,
                    weights={k: weights[k] for k in views} if weights else None,
                    resting_on=resting)

            def excess(f, views):
                """Each view's disagreement as a multiple of its trust limit."""
                e = {}
                for k in views:
                    if k in SCENE:
                        e[k] = f["outside_rms_px"][k] / TRUST_OUTSIDE_PX
                    else:
                        _, ppm = self._silhouette(cams[k], f["T"])
                        e[k] = (f["outside_rms_px"][k] / ppm / TRUST_OUTSIDE_MM
                                if ppm > 0 else float("inf"))
                return e

            views = list(obs)       # scene cameras first, as before: the fit is order-sensitive
            ## A resting cube is located by the scene cameras, in the table
            ## frame they measure in; with the resting prior even one scene
            ## view fixes it (x, y, yaw on a known plane).  The arm camera
            ## measures relative to the gripper and carries the arm's FK
            ## error, so it joins the base-frame fit only when the scene views
            ## cannot give a trusted resting fit, or once the cube is held.
            scene_views = [k for k in views if k in SCENE]
            f = None
            if resting is not None and scene_views:
                fs = fit(scene_views)
                es = excess(fs, scene_views)
                if max(es.values()) <= 1.0:
                    f, e, views = fs, es, scene_views
            if f is None:
                f = fit(views)
                e = excess(f, views)
            ## Two or more AGREEING views, any mix of scene and arm cameras.  If
            ## one view disagrees (an occluded silhouette, or the wrist camera
            ## carrying the arm's FK error), refit without it rather than let
            ## it veto views that agree.
            dropped = None
            if len(views) >= 3 and max(e.values()) > 1.0:
                dropped = max(e, key=e.get)
                rest = [k for k in views if k != dropped]
                f2 = fit(rest)
                e2 = excess(f2, rest)
                if max(e2.values()) <= 1.0:
                    f, e, views = f2, e2, rest
                else:
                    dropped = None
            out["fit"] = {"outside_rms_px": f["outside_rms_px"],
                          "rms_px": f["rms_px"],
                          "trust_excess": {k: round(v, 3) for k, v in e.items()},
                          "dropped_view": dropped}
            trusted = max(e.values()) <= 1.0 and (
                len(views) >= 2 or (resting is not None and views[0] in SCENE))
            out["fit"]["views_used"] = views
            ## Diagnostic: the pose from the scene cameras alone (base frame,
            ## no FK), to compare with what the arm camera sees on its own.
            if set(views) <= set(SCENE):
                self._T_scene = f["T"]
            elif len(scene_views) >= 2 or (resting is not None and scene_views):
                self._T_scene = fit(scene_views)["T"]
            self.T = f["T"]
            source = source or ("6-dof + gripper prior" if prior is not None
                                else "6-dof, one camera + motion prior"
                                if one_view else "6-dof")
            out["trusted"] = trusted
            if trusted:
                self._last_trusted = self.T
        elif prior is not None:
            self.T, source = prior, "gripper prior only (cube not seen)"
            out["trusted"] = False
        elif not obs:
            ## Out of both views and nothing to carry it: drop the track and
            ## re-acquire when it is back on the table.
            self.T = None

        ## The cube relative to the gripper from each arm camera ALONE: the
        ## camera and the fingers share the flange, so this does not carry the
        ## arm's FK error the way a base-frame pose does.
        for n in ([m for m in posed if m in obs] if self.T is not None else []):
            fw = BF.fit_box_6dof({n: posed[n]}, {n: obs[n]}, self.size, self.T,
                                 prior=self.T, prior_sigma=(10.0, 30.0),
                                 resting_on=resting)
            self._T_moving[n] = fw["T"]
            _, ppm = self._silhouette(posed[n], fw["T"])
            T_base_cube_n = self.T_base_ref @ fw["T"]
            out[f"T_flange_cube_{n}"] = np.linalg.inv(T_base_flange) @ T_base_cube_n
            if T_base_tcp is not None:
                out[f"T_tcp_cube_{n}"] = np.linalg.inv(T_base_tcp) @ T_base_cube_n
            out[f"{n}_only"] = {
                "outside_mm": (fw["outside_rms_px"][n] / ppm if ppm > 0
                               else float("inf")),
                "visible_fraction": weights.get(n)}
            out.setdefault("_moving_uv", {})[n] = posed[n].project_ref(
                BF.box_corners_T(self.T, self.size)).tolist()

        ## Overlay for debugging: each estimate projected into every camera.
        ##   scene = top+low alone, moving = the arm camera alone, final = used
        overlay = {}
        allcams = {n: self.rig[n] for n in SCENE}
        allcams.update(posed)
        moving_T = next(iter(self._T_moving.values()), None)
        for n, cam in allcams.items():
            o = {}
            for key, Tq in (("scene", self._T_scene), ("moving", moving_T),
                            ("final", self.T)):
                if Tq is not None:
                    uv = cam.project_ref(BF.box_corners_T(Tq, self.size))
                    if np.isfinite(uv).all():
                        o[key] = uv.tolist()
            overlay[n] = o
        out["_overlay"] = overlay
        if self._T_scene is not None and moving_T is not None:
            out["scene_vs_moving_mm"] = round(float(np.linalg.norm(
                self._T_scene[:3, 3] - moving_T[:3, 3]) * 1e3), 2)
        out["_masks"] = self.debug_masks
        out["source"] = source
        if self.T is not None and source is not None:
            out["T_ref_cube"] = self.T
            out["T_table_cube"] = self.T_tr @ self.T
            if self.T_base_ref is not None:
                out["T_base_cube"] = self.T_base_ref @ self.T
        return out


## ------------------------------------------------------------------ ##
## Drawing
## ------------------------------------------------------------------ ##

def draw(imgs_rgb, rig, size, res, title: str, masks: bool = False) -> np.ndarray:
    """Views side by side; with masks=True a second row shows each view's
    colour segmentation: grey = passes the colour test, white = blob the fit
    used (none means the view was not used)."""
    import cv2
    tiles = []
    for n in SCENE + (WRIST,):
        t = np.ascontiguousarray(imgs_rgb[n].copy())
        uv = None
        ov = res.get("_overlay", {}).get(n)
        if ov is not None:
            ## blue = top+low alone, green = arm camera alone, thin white = used
            for key, col, w in (("final", (235, 235, 235), 1), ("scene", (70, 150, 255), 2),
                                ("moving", (60, 220, 90), 2)):
                if key in ov:
                    q = np.asarray(ov[key])
                    for i, j in BF.BOX_EDGES:
                        cv2.line(t, tuple(int(v) for v in q[i]),
                                 tuple(int(v) for v in q[j]), col, w, cv2.LINE_AA)
            cv2.putText(t, "blue: top+low   green: wrist alone   white: used",
                        (8, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        elif n in SCENE and "T_ref_cube" in res:
            uv = rig[n].project_ref(BF.box_corners_T(res["T_ref_cube"], size))
        elif n in res.get("_moving_uv", {}):
            uv = np.asarray(res["_moving_uv"][n])
        if uv is not None:
            col = (60, 220, 90) if res.get("trusted") else (255, 150, 40)
            if np.isfinite(uv).all():
                for i, j in BF.BOX_EDGES:
                    cv2.line(t, tuple(int(v) for v in uv[i]),
                             tuple(int(v) for v in uv[j]), col, 2, cv2.LINE_AA)
        cv2.putText(t, n, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 2, cv2.LINE_AA)
        tiles.append(t)
    img = np.hstack(tiles)
    cv2.putText(img, title, (8, img.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (255, 255, 255), 2, cv2.LINE_AA)
    if masks:
        row = []
        for n in SCENE + (WRIST,):
            h, w = imgs_rgb[n].shape[:2]
            t = np.zeros((h, w, 3), np.uint8)
            passing, used = res.get("_masks", {}).get(n, (None, None))
            if passing is not None:
                t[passing] = (110, 110, 110)
            if used is not None:
                t[used] = (255, 255, 255)
            px = 0 if used is None else int(used.sum())
            cv2.putText(t, f"{n} mask: " + (f"used blob {px} px" if used is not None
                        else "no blob used"), (8, 22), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 220, 255), 2, cv2.LINE_AA)
            row.append(t)
        img = np.vstack([img, np.hstack(row)])
    return img


def _pose_txt(T: np.ndarray) -> str:
    from common import matrix_to_rpy
    p = T[:3, 3] * 1e3
    r = np.degrees(matrix_to_rpy(T[:3, :3]))
    return (f"[{p[0]:+.0f} {p[1]:+.0f} {p[2]:+.0f}] mm  "
            f"rpy [{r[0]:+.0f} {r[1]:+.0f} {r[2]:+.0f}]")


## ------------------------------------------------------------------ ##

def main() -> None:
    import av
    import cv2
    from common import DATA_ROOT, load_json
    from kinematics import JointFrameBridge, RobotFrames
    from rig import load_rig, load_stereo_rig
    from shape_sorter import CLASSES, SAT_MIN, VAL_MIN
    import tcp as TCP

    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", required=True)
    ap.add_argument("--episodes", nargs="*", type=int, default=None)
    ap.add_argument("--every", type=int, default=2,
                    help="process every Nth frame (50 fps recordings)")
    ap.add_argument("--origin-file", default=None,
                    help="board-origin JSON (default: newest)")
    ap.add_argument("--size", nargs=3, type=float,
                    default=[0.0315, 0.0315, 0.040], metavar=("W", "D", "H"))
    ap.add_argument("--object", default="cube")
    ap.add_argument("--out", default=None,
                    help="default: <session>/cube_track/")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--masks", action="store_true",
                    help="add a second row with each view's colour mask")
    ap.add_argument("--wrist", action="store_true",
                    help="also track with the right wrist camera, posed by FK x "
                         "its mount (needs the rig anchored)")
    args = ap.parse_args()

    sess = Session(Path(args.session))
    rig = load_stereo_rig(list(SCENE), prefer_intrinsics="factory")
    if args.origin_file:
        origin_path = Path(args.origin_file)
    else:
        hits = sorted((DATA_ROOT / "measurements").glob("*/origin.json"),
                      key=lambda p: p.stat().st_mtime)
        origin_path = hits[-1]
    origin = load_json(origin_path)
    if origin.get("ref_frame") != rig.ref_frame:
        raise SystemExit(f"{origin_path} is in {origin.get('ref_frame')}, "
                         f"the rig in {rig.ref_frame}")
    T_rt = np.asarray(origin["T_ref_board_row_major"], float)

    T_base_ref = None
    try:
        world = load_rig(list(SCENE), frame="base",
                         prefer_intrinsics="factory")
        T_base_ref = world[SCENE[0]].T_ref_cam @ np.linalg.inv(
            rig[SCENE[0]].T_ref_cam)
        print("  rig anchored: gripper prior ON")
    except Exception as e:  # noqa: BLE001
        print(f"  rig NOT anchored ({str(e).splitlines()[0]}):\n"
              f"  tracking from the cameras alone, no gripper prior")

    frames = RobotFrames()
    bridge = JointFrameBridge(frames.robot)
    ji = [frames.actuated_names.index(n) for n in ARM_JOINTS]
    size = tuple(args.size)
    out_root = Path(args.out) if args.out else sess.root / "cube_track"
    episodes = (args.episodes if args.episodes is not None
                else list(sess.episodes.index))

    moving = None
    if args.wrist:
        import camera_mount as CM
        from camera import load_intrinsics
        if T_base_ref is None:
            raise SystemExit("--wrist needs the rig anchored to the robot")
        mount = CM.resolve_mount(WRIST)
        moving = {WRIST: (load_intrinsics(WRIST, prefer="factory"),
                          np.asarray(mount["T_parent_optical"], float))}
        print(f"  {WRIST}: mount {mount['provenance']}")

    for ep in episodes:
        tr = Tracker(rig, T_rt, origin["grid"], size,
                     CLASSES[args.object]["hue"], SAT_MIN, VAL_MIN, T_base_ref,
                     moving_cameras=moving)
        d = out_root / f"episode_{ep:03d}"
        d.mkdir(parents=True, exist_ok=True)
        writer = None
        counts: Dict[str, int] = {}
        with (d / "track.jsonl").open("w") as log:
            for i, imgs in sess.frames(ep, SCENE + (WRIST,), args.every):
                st = np.asarray(sess.rows.at[i, "observation.state"], float)
                q = np.zeros(frames.num_actuated)
                q[ji] = st[:6]
                T_flange = frames.ee_pose(bridge.to_urdf(q), "right")
                T_tcp = TCP.tcp_pose(T_flange, "right")
                res = tr.step(imgs, st[GRIPPER_IDX], T_tcp, T_flange)
                key = (res["source"] or "none") + (
                    "" if res.get("trusted") else " (untrusted)")
                counts[key] = counts.get(key, 0) + 1

                rec = {"index": int(i), "episode": int(ep),
                       "t": (int(i) - int(sess.episodes.loc[ep,
                             "dataset_from_index"])) / sess.fps,
                       "frame": int(i) - int(sess.episodes.loc[ep, "dataset_from_index"]),
                       **{k: v for k, v in res.items()
                          if not k.startswith(("T_", "_"))}}
                for k in [k for k in res if k.startswith("T_")
                          and k != "T_ref_cube"]:
                    if k in res:
                        rec[k] = np.round(res[k], 6).tolist()
                log.write(json.dumps(rec) + "\n")

                if not args.no_video:
                    title = (f"ep {ep}  t {rec['t']:5.2f}s  "
                             f"{'TRUSTED' if res.get('trusted') else 'untrusted'} "
                             f"[{'+'.join(res.get('seen_by', [])) or 'no view'}]  "
                             f"{res['source'] or 'no track'}"
                             + (f"  table {_pose_txt(res['T_table_cube'])}"
                                if "T_table_cube" in res else "")
                             + ("  HELD" if res["held"] else ""))
                    img = draw(imgs, rig, size, res, title, masks=args.masks)
                    if writer is None:
                        writer = av.open(str(d / "overlay.mp4"), "w")
                        s = writer.add_stream(
                            "libx264", rate=max(1, sess.fps // args.every))
                        s.width, s.height = img.shape[1], img.shape[0]
                        s.pix_fmt = "yuv420p"
                    for pkt in writer.streams.video[0].encode(
                            av.VideoFrame.from_ndarray(img, format="rgb24")):
                        writer.mux(pkt)
        if writer is not None:
            for pkt in writer.streams.video[0].encode():
                writer.mux(pkt)
            writer.close()
        print(f"  episode {ep}: " + ", ".join(
            f"{k} {v}" for k, v in sorted(counts.items())) + f"  -> {d}")


if __name__ == "__main__":
    main()
