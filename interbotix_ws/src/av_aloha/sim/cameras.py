"""Where each sim camera sits and what lens it has, from the real calibration.

Every camera the real rig records gets a sim twin with the SAME name, the
same 640x480 resolution and the same intrinsics, so a policy sees the same
image geometry in sim and on hardware:

    top_scene, low_scene   static D405s on the rig          world-fixed
    right_wrist            D405 on the right gripper         rides right_gripper_base
    oak_left, oak_right    OAK stereo pair on the middle arm rides middle_camera

WHERE THE NUMBERS COME FROM, IN PRIORITY ORDER
==============================================
Intrinsics:  the D405 factory calibration on disk (reconstruction.load_intrinsics),
             falling back to a nominal 78 deg HFOV pinhole.
Extrinsics:
  1. calibrated -- calibration/ee_camera_transforms.json (written by
     scene_extrinsics.py `write` after `anchor`).  This is the real answer.
  2. params/cameras.json -- written by fit_camera.py, which fits a camera's
     pose to clicks on RECORDED dataset frames (fingertip FK as the 3D
     points).  No lab time needed; a good cross-check on (1).
  3. the estimates in ESTIMATES below, eyeballed from top_scene frames.
     Good to a few cm and a few degrees.  The scene renders, but do not
     train a sim-to-real policy on these.

`resolve_cameras()` prints which source each camera used.  The wrist camera
uses the nominal mount from calibration/camera_mount.py (never hand-eye
calibrated) unless ee_camera_transforms.json has a calibrated entry.

DISTORTION
==========
MuJoCo renders a perfect pinhole.  The D405 colour stream has mild barrel
distortion (k1 ~ -0.054, a few px at the corners).  `Distorter` warps a
pinhole render into the real lens model with one cv2.remap per frame, using
the factory coefficients.  inverse_brown_conrady runs pixel -> ray, which is
exactly the direction a remap needs: for each REAL pixel, which pinhole
pixel does its ray land on.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

import numpy as np

import _giava_paths  # noqa: F401

HERE = Path(__file__).resolve().parent
AV_ALOHA = _giava_paths.AV_ALOHA
for _p in (AV_ALOHA / "reconstruction", AV_ALOHA / "calibration"):
    if str(_p) not in __import__("sys").path:
        __import__("sys").path.append(str(_p))

CAMERAS_JSON = HERE / "params" / "cameras.json"
EE_TRANSFORMS = AV_ALOHA / "calibration" / "ee_camera_transforms.json"

## MuJoCo cameras look down -z with +y up; OpenCV optical frames look down
## +z with +y down.  A pi rotation about the shared +x axis converts.
R_CV_FROM_MJ = np.diag([1.0, -1.0, -1.0])

## Nominal wrist mount, copied from calibration/camera_mount.py (which
## documents the derivation): MuJoCo-convention camera in right_gripper_base.
WRIST_MJ_POS = (0.0, -0.0824748, -0.0095955)
WRIST_MJ_EULER = (2.70525955359, 0.0, 0.0)

## OAK pair on the middle arm.  Nominal: the pair straddles middle_camera's
## origin along its local x with the baseline camera_manager expects, looking
## along the link's +x... -- the true mount was never measured, which is why
## this is flagged.  fit_camera.py can fit it from recorded oak frames.
OAK_BASELINE_M = 0.062


def _rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=float)


def _rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=float)


def _rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=float)


def look_at_cv(eye, target, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """T_world_optical (OpenCV) for a camera at `eye` looking at `target`."""
    eye = np.asarray(eye, float)
    z = np.asarray(target, float) - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, np.asarray(up, float))
    if np.linalg.norm(x) < 1e-6:
        x = np.array([1.0, 0.0, 0.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    T = np.eye(4)
    T[:3, :3] = np.stack([x, y, z], axis=1)
    T[:3, 3] = eye
    return T


## Eyeballed from the 2026-09-07 shape_sorter top_scene / low_scene frames:
## top_scene sits high above the operator side looking down and away (the
## shelves behind the far edge are in view); low_scene sits at table height
## on the operator side, looking across at the shape sorter.  Refine with
## fit_camera.py or the lab anchor.
ESTIMATES = {
    "top_scene": look_at_cv(eye=(0.0, 0.62, 1.05), target=(0.0, -0.05, 0.0)),
    "low_scene": look_at_cv(eye=(0.0, 0.42, 0.06), target=(0.0, -0.6, 0.05)),
}


@dataclass
class SimCamera:
    name: str
    parent: str                 # "world" or a MuJoCo body name
    T_parent_optical: np.ndarray  # OpenCV convention
    width: int = 640
    height: int = 480
    fx: float = 390.0
    fy: float = 390.0
    cx: float = 320.0
    cy: float = 240.0
    model: str = "none"
    coeffs: tuple = ()
    source: str = "unknown"
    intrinsics_source: str = "nominal"
    meta: Dict = field(default_factory=dict)

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1.0]])

    def mj_pos_quat(self):
        """Position and wxyz quaternion of the MuJoCo camera in its parent."""
        from scipy.spatial.transform import Rotation as R
        R_mj = self.T_parent_optical[:3, :3] @ R_CV_FROM_MJ
        q = R.from_matrix(R_mj).as_quat()          # xyzw
        return self.T_parent_optical[:3, 3].copy(), np.array([q[3], q[0], q[1], q[2]])

    def to_dict(self):
        return {
            "parent": self.parent,
            "T_parent_optical": np.asarray(self.T_parent_optical).tolist(),
            "width": self.width, "height": self.height,
            "fx": self.fx, "fy": self.fy, "cx": self.cx, "cy": self.cy,
            "model": self.model, "coeffs": list(self.coeffs),
            "source": self.source, "intrinsics_source": self.intrinsics_source,
            "meta": self.meta,
        }


# ---------------------------------------------------------------------- #
# intrinsics
# ---------------------------------------------------------------------- #
def _load_intrinsics(name: str) -> dict:
    """fx, fy, cx, cy, model, coeffs for a real camera, or a nominal pinhole."""
    try:
        from camera import load_intrinsics  # reconstruction/camera.py
        cam = load_intrinsics(name)
        return dict(width=cam.width, height=cam.height, fx=cam.fx, fy=cam.fy,
                    cx=cam.cx, cy=cam.cy, model=cam.model,
                    coeffs=tuple(cam.coeffs), intrinsics_source=cam.source)
    except Exception:
        pass
    ## OAK and anything without a file: 640x480 with the D405's ~78 deg HFOV.
    ## The OAK crop's real FOV differs -- calibrate it before trusting oak_*.
    f = 320.0 / np.tan(np.radians(78.5) / 2)
    return dict(width=640, height=480, fx=f, fy=f, cx=320.0, cy=240.0,
                model="none", coeffs=(), intrinsics_source="nominal 78.5 deg HFOV")


# ---------------------------------------------------------------------- #
# extrinsics
# ---------------------------------------------------------------------- #
def _calibrated_entry(name: str) -> Optional[dict]:
    try:
        doc = json.loads(EE_TRANSFORMS.read_text())
    except Exception:
        return None
    entry = (doc.get("cameras") or {}).get(name)
    if not entry or "matrix_4x4_row_major" not in entry:
        return None
    if not str(entry.get("provenance", "")).startswith("calibrated"):
        return None
    return entry


def _fitted_entry(name: str) -> Optional[dict]:
    try:
        doc = json.loads(CAMERAS_JSON.read_text())
    except Exception:
        return None
    return (doc.get("cameras") or {}).get(name)


def _wrist_nominal() -> np.ndarray:
    R_mj = _rot_x(WRIST_MJ_EULER[0])   # euler (a, 0, 0)
    T = np.eye(4)
    T[:3, :3] = R_mj @ R_CV_FROM_MJ
    T[:3, 3] = WRIST_MJ_POS
    return T


def _oak_nominal(side: str) -> np.ndarray:
    """OAK optical frame in the middle_camera body.  The camera_cover mesh
    faces the link's +x; the image's 'right' is the link's -y.  UNMEASURED."""
    R = np.array([[0.0, 0.0, 1.0],
                  [-1.0, 0.0, 0.0],
                  [0.0, -1.0, 0.0]])   # columns: cv x, y, z in link frame
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = [0.03, (0.5 if side == "left" else -0.5) * OAK_BASELINE_M, 0.0]
    return T


DEFAULT_SET = ("top_scene", "low_scene", "right_wrist", "oak_left", "oak_right")
PARENTS = {
    "top_scene": "world", "low_scene": "world",
    "right_wrist": "right_gripper_base", "left_wrist": "left_gripper_base",
    "oak_left": "middle_camera", "oak_right": "middle_camera",
}


def resolve_cameras(names=DEFAULT_SET, verbose: bool = True) -> Dict[str, SimCamera]:
    out = {}
    for name in names:
        intr = _load_intrinsics(name)
        parent = PARENTS[name]
        cal = _calibrated_entry(name)
        fit = _fitted_entry(name)
        if cal is not None:
            T = np.asarray(cal["matrix_4x4_row_major"], float)
            parent = "world" if cal.get("rigid_to") == "base" else cal.get("rigid_to", parent)
            source = f"calibrated ({cal.get('provenance')})"
        elif fit is not None:
            T = np.asarray(fit["T_parent_optical"], float)
            parent = fit.get("parent", parent)
            source = f"fit_camera.py ({fit.get('meta', {}).get('note', 'clicks')})"
            for k in ("fx", "fy", "cx", "cy"):
                if k in fit and fit.get("fit_intrinsics"):
                    intr[k] = fit[k]
        elif name in ESTIMATES:
            T = ESTIMATES[name]
            source = "ESTIMATE (eyeballed; run fit_camera.py or the lab anchor)"
        elif name.endswith("_wrist"):
            T = _wrist_nominal()
            source = "nominal mount (camera_mount.py; never hand-eye calibrated)"
        elif name.startswith("oak_"):
            T = _oak_nominal(name.split("_")[1])
            source = "nominal OAK mount (UNMEASURED)"
        else:
            raise KeyError(name)
        out[name] = SimCamera(name=name, parent=parent, T_parent_optical=T,
                              source=source, **intr)
        if verbose:
            print(f"[cameras] {name:11s} {parent:20s} {source}; "
                  f"intrinsics: {intr['intrinsics_source']}")
    return out


# ---------------------------------------------------------------------- #
# lens distortion, applied after rendering
# ---------------------------------------------------------------------- #
class Distorter:
    """Warp a pinhole render (same K) into the real lens model."""

    def __init__(self, cam: SimCamera):
        import cv2
        self._cv2 = cv2
        self.identity = cam.model in ("none", "") or not np.any(cam.coeffs)
        if self.identity:
            return
        from camera import PinholeCamera
        real = PinholeCamera(name=cam.name, width=cam.width, height=cam.height,
                             fx=cam.fx, fy=cam.fy, cx=cam.cx, cy=cam.cy,
                             model=cam.model, coeffs=cam.coeffs)
        u, v = np.meshgrid(np.arange(cam.width, dtype=float),
                           np.arange(cam.height, dtype=float))
        rays = real.unproject(np.stack([u.ravel(), v.ravel()], -1))
        self.map_x = (rays[:, 0] * cam.fx + cam.cx).reshape(u.shape).astype(np.float32)
        self.map_y = (rays[:, 1] * cam.fy + cam.cy).reshape(u.shape).astype(np.float32)

    def __call__(self, img: np.ndarray) -> np.ndarray:
        if self.identity:
            return img
        return self._cv2.remap(img, self.map_x, self.map_y, self._cv2.INTER_LINEAR,
                               borderMode=self._cv2.BORDER_REPLICATE)


def project_world(cam: SimCamera, T_world_optical: np.ndarray, p_world) -> np.ndarray:
    """Pinhole projection (no distortion) of world points; for checks/overlays."""
    p = np.atleast_2d(np.asarray(p_world, float))
    T = np.linalg.inv(T_world_optical)
    pc = p @ T[:3, :3].T + T[:3, 3]
    uv = np.stack([cam.fx * pc[:, 0] / pc[:, 2] + cam.cx,
                   cam.fy * pc[:, 1] / pc[:, 2] + cam.cy], -1)
    uv[pc[:, 2] <= 0] = np.nan
    return uv
