"""Build the GIAVA tabletop scene for MuJoCo from giava.urdf.

    python sim/build_scene.py                 # write generated/giava_scene.xml + preview PNGs
    python sim/build_scene.py --task peg      # include the peg-insertion objects
    python sim/build_scene.py --view          # open the interactive viewer

WHY BUILD FROM THE URDF, NOT FROM gym_av_aloha's aloha.xml
==========================================================
giava.urdf is where the rig's MEASURED geometry lives: the 1040 mm base
spacing (2026-08-19 ruler + FK check), the touch-calibrated left base
(2026-09-03), the rotated finger carriage, the fingertip boxes.  The MuJoCo
model in gym_av_aloha is the ALOHA-2 stationary rig: bases at +-0.469, the
middle arm 545 mm out (measured 419), and the aluminium cage of that rig
rather than ours.  Building from the URDF means a fix there reaches the sim
automatically, and the sim, the IK and the capsule gate agree on where
every link is.

WHAT THIS ADDS ON TOP OF THE URDF
=================================
  * the table (surface at world z = 0), the black extrusion frame, base
    plates, corner struts, a floor and a backdrop "room"     params/scene.json
  * cameras with the real names, intrinsics and poses        cameras.py
  * actuators: the right arm gets torque motors driven by the Dynamixel
    model in actuator.py; the left and middle arms HOLD their named pose
    with stiff position servos (they sit at rest on the real table too)
  * the right gripper: both fingers coupled by an equality, one force
    actuator driven by actuator.GripperServo
  * a TCP site at the measured closed-fingertip point (127.5 mm along
    gripper_base +z, calibration/tcp_offsets.json)

TWO URDF PROBLEMS THIS WORKS AROUND (giava.urdf itself is not edited)
=====================================================================
  1. right/left_gripper_plate and *_gripper_camera each carry a COPY of
     gripper_base's 0.42 kg inertial, so the wrist would hold ~1.26 kg
     instead of ~0.48.  IK never noticed (pyroki is kinematics only); the
     dynamics would.  Here the plate gets ~0 and the camera gets a D405's
     ~60 g.  Worth fixing in the URDF.
  2. the base links have <mass> without <inertia>, which MuJoCo rejects.
     They are welded to the world, so a nominal inertia is harmless.

COLLISION LAYOUT (contype / conaffinity bits)
=============================================
  bit 1  world: table, frame, floor, task objects
  bit 2  the ACTIVE arm (right)
  bit 4  the HELD arms (left, middle)
Active arm collides with world + objects, not with itself (the meshes
overlap at the joints, and self-collision is the IK's job).  Held arms
collide with objects only, so their rest pose on the table cannot fight
the table.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Callable, Dict, Optional

import numpy as np

import os
os.environ.setdefault("MUJOCO_GL", "egl")   # headless; unset it for the viewer

import _giava_paths  # noqa: F401

import mujoco

from actuator import ARM_JOINTS, load_params
import cameras as C
import textures as T

HERE = Path(__file__).resolve().parent
REPO = _giava_paths.REPO_ROOT
URDF = REPO / "giava.urdf"
GEN = HERE / "generated"
SCENE_JSON = HERE / "params" / "scene.json"
TCP_JSON = _giava_paths.AV_ALOHA / "calibration" / "tcp_offsets.json"

ACTIVE_ARM = "right"
HELD_ARMS = ("left", "middle")
WORLD_BIT, ACTIVE_BIT, HELD_BIT = 1, 2, 4
D405_MASS = 0.060

ARM_JOINT_NAMES = {
    "right": [f"right_{j}" for j in ARM_JOINTS],
    "left": [f"left_{j}" for j in ARM_JOINTS],
    "middle": ["middle_base", "middle_shoulder", "middle_upper_arm", "middle_upper_forearm",
               "middle_lower_forearm", "middle_wrist", "middle_pan"],
}


def load_scene_cfg(path: Path = SCENE_JSON) -> dict:
    return json.loads(Path(path).read_text())


# ---------------------------------------------------------------------- #
# URDF -> MjSpec
# ---------------------------------------------------------------------- #
def _mesh_dir() -> Path:
    """giava.urdf's meshes come from three folders; MuJoCo's URDF importer
    strips paths, so gather them (as symlinks) into one."""
    d = GEN / "meshes"
    d.mkdir(parents=True, exist_ok=True)
    for f in set(re.findall(r'filename="([^"]+)"', URDF.read_text())):
        src = (REPO / f).resolve()
        dst = d / Path(f).name
        if not dst.exists():
            dst.symlink_to(src)
    return d


def patched_urdf_text() -> str:
    tree = ET.parse(URDF)
    root = tree.getroot()
    for link in root.findall("link"):
        lname = link.get("name")
        inert = link.find("inertial")
        if inert is not None and inert.find("inertia") is None:
            ET.SubElement(inert, "inertia", ixx="1e-3", iyy="1e-3", izz="1e-3",
                          ixy="0", ixz="0", iyz="0")
        for kind in ("visual", "collision"):
            for i, el in enumerate(link.findall(kind)):
                el.set("name", f"{lname}__{kind}{i}")
    mj = ET.Element("mujoco")
    ET.SubElement(mj, "compiler", meshdir=str(_mesh_dir()), balanceinertia="true",
                  discardvisual="false", strippath="true", fusestatic="false")
    root.insert(0, mj)
    return ET.tostring(root, encoding="unicode")


def _fix_inertials(spec: mujoco.MjSpec):
    for arm in ("right", "left"):
        plate = spec.body(f"{arm}_gripper_plate")
        cam = spec.body(f"{arm}_gripper_camera")
        if plate is not None:
            plate.explicitinertial = True
            plate.mass = 1e-4
            plate.inertia = [1e-8, 1e-8, 1e-8]
            plate.fullinertia = [np.nan] * 6
        if cam is not None:
            cam.explicitinertial = True
            cam.mass = D405_MASS
            cam.ipos = list(C.WRIST_MJ_POS)
            cam.inertia = [2e-5, 2e-5, 2e-5]
            cam.fullinertia = [np.nan] * 6
            cam.iquat = [1, 0, 0, 0]


def _arm_of(name: str) -> Optional[str]:
    for arm in ("right", "left", "middle"):
        if name.startswith(arm + "_"):
            return arm
    return None


def _set_geom_classes(spec: mujoco.MjSpec):
    for g in spec.geoms:
        name = g.name or ""
        arm = _arm_of(name)
        if "__visual" in name:
            g.contype = 0
            g.conaffinity = 0
            g.group = 2
            g.density = 0
            g.mass = 0
        elif "__collision" in name:
            g.group = 3
            g.rgba = [0.5, 0.2, 0.2, 0.4]
            if arm == ACTIVE_ARM:
                g.contype, g.conaffinity = ACTIVE_BIT, WORLD_BIT
            else:
                g.contype, g.conaffinity = HELD_BIT, 0
            if "finger" in name:
                g.friction = [1.5, 0.02, 0.002]
                g.condim = 4
                g.solref = [0.004, 1.0]


# ---------------------------------------------------------------------- #
# scene dressing
# ---------------------------------------------------------------------- #
def _add_texture(spec, name, img: np.ndarray):
    """Texture from an image, via a PNG in generated/textures/ so the saved
    XML (generated/giava_scene.xml) is self-contained and opens in the
    stock MuJoCo viewer.  (In-memory texture buffers cannot be exported.)
    domain_rand.py still rewrites model.tex_data at runtime."""
    ## written row-flipped: MuJoCo stores a loaded PNG with its rows in the
    ## opposite order to a raw buffer, and the orientation everything was
    ## checked against (compare_real, the wall checker test, domain_rand's
    ## tex_data writes) is the raw-buffer one
    p = T.write_png(GEN / "textures" / f"{name}.png", np.ascontiguousarray(img[::-1]))
    return spec.add_texture(name=name, type=mujoco.mjtTexture.mjTEXTURE_2D, file=str(p))


def _material(spec, name, tex=None, rgba=(1, 1, 1, 1), texrepeat=(1, 1),
              texuniform=False, specular=0.2, shininess=0.2, reflectance=0.0):
    m = spec.add_material(name=name)
    if tex is not None:
        textures = [""] * 10
        textures[int(mujoco.mjtTextureRole.mjTEXROLE_RGB)] = tex
        m.textures = textures
    m.rgba = list(rgba)
    m.texrepeat = list(texrepeat)
    m.texuniform = texuniform
    m.specular = specular
    m.shininess = shininess
    m.reflectance = reflectance
    return m


def _static_box(body, name, center, half, material, contype=WORLD_BIT,
                conaffinity=WORLD_BIT | ACTIVE_BIT | HELD_BIT, quat=None, group=0):
    g = body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX,
                      pos=list(map(float, center)), size=list(map(float, half)),
                      material=material, contype=contype, conaffinity=conaffinity,
                      group=group)
    if quat is not None:
        g.quat = list(quat)
    return g


def add_tabletop(spec: mujoco.MjSpec, cfg: dict, seed: int = 0):
    rng = np.random.default_rng(seed)
    w = spec.worldbody
    tb, fr, rm = cfg["table"], cfg["frame"], cfg["room"]

    real_table = [p for p in T.real_textures("table") if "coverage" not in p.name]
    table_img = (T.load_resized(real_table[-1], T.TABLE_TEX) if real_table
                 else T.wood(rng))
    _add_texture(spec, "tex_table", table_img)
    _add_texture(spec, "tex_wall", T.lab_backdrop(rng))
    real_far = T.real_textures("backdrop")
    ## textures_from_real.py writes the wall as seen from the table (texture
    ## left = world +x); the box projection shows it mirrored, hence [:, ::-1]
    _add_texture(spec, "tex_wall_far", (T.load_resized(real_far[-1], T.WALL_TEX)[:, ::-1] if real_far
                 else T.lab_backdrop(np.random.default_rng(seed + 1))))
    _add_texture(spec, "tex_floor", np.full(T.FLOOR_TEX + (3,), (96, 98, 100), np.uint8))
    _material(spec, "mat_table", "tex_table", specular=0.25, shininess=0.3)
    _material(spec, "mat_wall", "tex_wall", specular=0.0, shininess=0.0)
    _material(spec, "mat_wall_far", "tex_wall_far", specular=0.0, shininess=0.0)
    _material(spec, "mat_floor", "tex_floor", texrepeat=(8, 8), texuniform=True)
    _material(spec, "mat_frame", None, rgba=(0.06, 0.06, 0.07, 1), specular=0.5, shininess=0.5)
    _material(spec, "mat_strut", None, rgba=(0.55, 0.56, 0.58, 1), specular=0.6, shininess=0.6)

    ## table: surface exactly at z = 0
    cx, cy = (tb["x_min"] + tb["x_max"]) / 2, (tb["y_min"] + tb["y_max"]) / 2
    hx, hy = (tb["x_max"] - tb["x_min"]) / 2, (tb["y_max"] - tb["y_min"]) / 2
    _static_box(w, "table", (cx, cy, -tb["thickness"] / 2), (hx, hy, tb["thickness"] / 2), "mat_table")
    leg_h = tb["height_above_floor"] - tb["thickness"]
    for i, (sx, sy) in enumerate([(-1, -1), (1, -1), (-1, 1), (1, 1)]):
        _static_box(w, f"table_leg{i}", (cx + sx * (hx - 0.05), cy + sy * (hy - 0.05),
                                         -tb["thickness"] - leg_h / 2),
                    (0.03, 0.03, leg_h / 2), "mat_strut", conaffinity=0, contype=0)

    ## black extrusion frame on the table
    ## Each bar is a centre line [x0, y0, x1, y1] lying on the table.
    bw, bh = fr["bar_width"] / 2, fr["bar_height"] / 2
    for name, (ax, ay, bx_, by_) in fr["bars"].items():
        L = float(np.hypot(bx_ - ax, by_ - ay))
        yaw = float(np.arctan2(by_ - ay, bx_ - ax))
        _static_box(w, f"frame_{name}", ((ax + bx_) / 2, (ay + by_) / 2, bh),
                    (L / 2 + bw, bw, bh), "mat_frame",
                    quat=(np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)))
    outer = np.array([v for k, v in fr["bars"].items() if k.startswith("outer")])
    x0, x1 = outer[:, [0, 2]].min(), outer[:, [0, 2]].max()
    y0, y1 = outer[:, [1, 3]].min(), outer[:, [1, 3]].max()
    if fr.get("corner_struts", True):
        ## angled struts from each outer corner down and out to the floor
        for i, (sx, sy) in enumerate([(-1, -1), (1, -1), (-1, 1), (1, 1)]):
            px = (x1 if sx > 0 else x0)
            py = (y1 if sy > 0 else y0)
            L = 0.55
            ang = np.radians(40)
            c = np.array([px + sx * 0.5 * L * np.cos(ang) * 0.7,
                          py + sy * 0.5 * L * np.cos(ang) * 0.7,
                          -0.5 * L * np.sin(ang) + 0.02])
            d = np.array([sx * 0.7 * np.cos(ang), sy * 0.7 * np.cos(ang), -np.sin(ang)])
            d /= np.linalg.norm(d)
            q = np.zeros(4)
            mujoco.mju_quatZ2Vec(q, d)
            _static_box(w, f"strut{i}", c, (0.01, 0.01, L / 2), "mat_strut",
                        contype=0, conaffinity=0, quat=q)

    ## base plates: the bases sit 20 mm above the table plane (URDF z = 0.020)
    for arm, (bx, by) in {"right": (-0.52, -0.019), "left": (0.535, -0.021),
                          "middle": (0.0, 0.40)}.items():
        body = spec.body(f"{arm}_base_link")
        if body is not None:
            bx, by = float(body.pos[0]), float(body.pos[1])
            top = float(body.pos[2])
        else:
            top = 0.02
        _static_box(w, f"{arm}_plate", (bx, by, top / 2), (0.075, 0.075, top / 2), "mat_frame")

    ## floor + room
    fz = rm["floor_z"]
    w.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, pos=[0, 0, fz],
               size=[rm["half_x"], rm["half_y"], 0.05], material="mat_floor",
               contype=WORLD_BIT, conaffinity=WORLD_BIT)
    H = rm["height"]
    ## MuJoCo projects a 2D texture onto a box ALONG THE BOX'S LOCAL z, so a
    ## wall must be a thin box whose local z is its face normal (pointing at
    ## the table) -- otherwise one texture row is smeared across the whole
    ## face.  quat = rotation taking local z to the inward normal.
    r2 = np.sqrt(0.5)
    fy = rm.get("far_wall_y", -rm["half_y"])
    walls = {
        "wall_far": ((0, fy, fz + H / 2), (rm["half_x"], H / 2, 0.01), (r2, -r2, 0, 0)),
        "wall_near": ((0, rm["half_y"], fz + H / 2), (rm["half_x"], H / 2, 0.01), (r2, r2, 0, 0)),
        "wall_left": ((rm["half_x"], 0, fz + H / 2), (rm["half_y"], H / 2, 0.01), (0.5, 0.5, -0.5, -0.5)),
        "wall_right": ((-rm["half_x"], 0, fz + H / 2), (rm["half_y"], H / 2, 0.01), (0.5, 0.5, 0.5, 0.5)),
        "ceiling": ((0, 0, fz + H), (rm["half_x"], rm["half_y"], 0.01), (0, 1, 0, 0)),
    }
    for name, (c, h, q) in walls.items():
        _static_box(w, name, c, h, "mat_wall_far" if name == "wall_far" else "mat_wall",
                    contype=0, conaffinity=0, group=1, quat=q)

    ## lab lighting: overhead fluorescent banks + a fill.  domain_rand.py
    ## moves and recolours these; keep the names stable.
    for i, (lx, ly) in enumerate([(-0.6, -0.3), (0.6, -0.3), (-0.6, 0.6), (0.6, 0.6)]):
        L = w.add_light(name=f"ceiling{i}", pos=[lx, ly, fz + H - 0.05], dir=[0, 0, -1],
                        diffuse=[0.32, 0.32, 0.31], specular=[0.05, 0.05, 0.05],
                        castshadow=(i == 0), cutoff=80, exponent=1)
        L.type = mujoco.mjtLightType.mjLIGHT_SPOT
    sun = w.add_light(name="fill", pos=[0, 0, 2.0], dir=[0.2, 0.3, -1],
                      diffuse=[0.25, 0.25, 0.25], specular=[0, 0, 0], castshadow=False)
    sun.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL

    spec.visual.headlight.ambient = [0.28, 0.28, 0.28]
    spec.visual.headlight.diffuse = [0.15, 0.15, 0.15]
    spec.visual.headlight.specular = [0, 0, 0]
    spec.visual.quality.shadowsize = 4096
    spec.visual.map.znear = 0.01
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 960


def add_cameras(spec: mujoco.MjSpec, cams: Dict[str, "C.SimCamera"]):
    for name, cam in cams.items():
        parent = spec.worldbody if cam.parent == "world" else spec.body(cam.parent)
        if parent is None:
            print(f"[build] skipping camera {name}: no body {cam.parent}")
            continue
        pos, quat = cam.mj_pos_quat()
        c = parent.add_camera(name=name, pos=pos.tolist(), quat=quat.tolist())
        c.resolution = [cam.width, cam.height]
        c.sensor_size = [cam.width * 1e-5, cam.height * 1e-5]
        c.focal_pixel = [cam.fx, cam.fy]
        ## MuJoCo's principal point is an offset from the image centre, and
        ## its x sign is MIRRORED relative to OpenCV's (y agrees).  Measured,
        ## not assumed: selftest.py renders markers and compares them with
        ## the OpenCV pinhole projection (<1 px with this, ~9 px without).
        c.principal_pixel = [-(cam.cx - cam.width / 2.0), cam.cy - cam.height / 2.0]
    ## free-look viewing cameras for humans
    spec.worldbody.add_camera(name="overview", pos=[0.0, 1.6, 1.1],
                              xyaxes=[-1, 0, 0, 0, -0.55, 0.85])


def add_tcp_site(spec: mujoco.MjSpec):
    try:
        tcp = json.loads(TCP_JSON.read_text())["arms"]
    except Exception:
        tcp = {}
    for arm in ("right", "left"):
        body = spec.body(f"{arm}_gripper_base")
        if body is None:
            continue
        xyz = tcp.get(arm, {}).get("translation_xyz_m", [0, 0, 0.12753])
        body.add_site(name=f"{arm}_tcp", pos=list(xyz), size=[0.004, 0, 0],
                      rgba=[1, 0.2, 0.2, 1], group=4)


def add_actuators(spec: mujoco.MjSpec, act_params: dict):
    """Right arm: torque motors (driven by actuator.ServoBank) + gripper force.
    Held arms: stiff position servos at their pose."""
    for j in ARM_JOINTS:
        jp = act_params["joints"][j]
        jt = spec.joint(f"right_{j}")
        jt.armature = float(jp["armature"])
        jt.frictionloss = float(jp["frictionloss"])
        jt.damping = float(jp["damping"])
        a = spec.add_actuator(name=f"right_{j}", target=f"right_{j}",
                              trntype=mujoco.mjtTrn.mjTRN_JOINT)
        a.set_to_motor()
        a.ctrllimited = False
    ## gripper: drive the left finger, couple the right finger to it
    for f in ("right_left_finger", "right_right_finger"):
        jt = spec.joint(f)
        jt.damping = 5.0
        jt.armature = 0.01
        jt.range = [0.010, float(_finger_open_limit(act_params))]
    a = spec.add_actuator(name="right_gripper", target="right_left_finger",
                          trntype=mujoco.mjtTrn.mjTRN_JOINT)
    a.set_to_motor()
    a.ctrllimited = False
    eq = spec.add_equality(name="right_finger_couple", type=mujoco.mjtEq.mjEQ_JOINT,
                           name1="right_right_finger", name2="right_left_finger")
    eq.data[:5] = [0, 1, 0, 0, 0]
    eq.solref = [0.005, 1]

    for arm in HELD_ARMS:
        for jn in ARM_JOINT_NAMES[arm]:
            jt = spec.joint(jn)
            if jt is None:
                continue
            jt.damping = 20.0
            jt.armature = 0.1
            a = spec.add_actuator(name=jn, target=jn, trntype=mujoco.mjtTrn.mjTRN_JOINT)
            a.set_to_position(kp=400.0, kv=0.0)
            a.ctrllimited = False
        if arm == "left":
            for f in ("left_left_finger", "left_right_finger"):
                jt = spec.joint(f)
                jt.damping = 20.0
                a = spec.add_actuator(name=f, target=f, trntype=mujoco.mjtTrn.mjTRN_JOINT)
                a.set_to_position(kp=200.0, kv=0.0)
                a.ctrllimited = False


def _finger_open_limit(act_params: dict) -> float:
    """The real gripper stops mechanically at motor angle -0.376 when
    commanded 0.0 (open); map that to finger travel."""
    from actuator import GripperServo
    return float(GripperServo.angle_to_finger(act_params["gripper"]["open_stop_rad"]))


def build_spec(task: Optional[Callable] = None, act_params: Optional[dict] = None,
               scene_cfg: Optional[dict] = None, camera_names=C.DEFAULT_SET,
               verbose: bool = True, seed: int = 0) -> mujoco.MjSpec:
    act_params = act_params or load_params()
    scene_cfg = scene_cfg or load_scene_cfg()
    spec = mujoco.MjSpec.from_string(patched_urdf_text())
    spec.modelname = "giava_tabletop"
    ## strippath (needed for the URDF meshes) also strips texture paths, so
    ## textures are looked up here -- see _add_texture
    spec.texturedir = str(GEN / "textures")
    ph = scene_cfg["physics"]
    spec.option.timestep = ph["timestep"]
    spec.option.integrator = getattr(mujoco.mjtIntegrator, f"mjINT_{ph['integrator'].upper()}")
    spec.option.cone = getattr(mujoco.mjtCone, f"mjCONE_{ph['cone'].upper()}")
    spec.option.impratio = ph["impratio"]
    spec.option.noslip_iterations = 0

    _fix_inertials(spec)
    _set_geom_classes(spec)
    add_tabletop(spec, scene_cfg, seed=seed)
    add_tcp_site(spec)
    add_actuators(spec, act_params)
    add_cameras(spec, C.resolve_cameras(camera_names, verbose=verbose))
    if task is not None:
        task(spec)
    return spec


def build_model(**kw):
    spec = build_spec(**kw)
    return spec, spec.compile()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--task", choices=["none", "peg"], default="none")
    ap.add_argument("--view", action="store_true", help="interactive viewer")
    ap.add_argument("--no-png", action="store_true")
    args = ap.parse_args()

    task = None
    if args.task == "peg":
        from tasks.peg_insertion import PegInsertion
        task = PegInsertion().add_to_spec
    spec, model = build_model(task=task)
    GEN.mkdir(parents=True, exist_ok=True)
    out = GEN / "giava_scene.xml"
    out.write_text(spec.to_xml())
    print(f"[build] {model.nbody} bodies, {model.njnt} joints, {model.nu} actuators, "
          f"{model.ncam} cameras -> {out}")

    if not args.no_png or args.view:
        from sim_env import GiavaSim
        sim = GiavaSim(spec=spec, model=model)
        sim.reset()
        if not args.no_png:
            paths = sim.save_camera_grid(GEN / "preview")
            print(f"[build] previews: {paths}")
        if args.view:
            sim.launch_viewer()


if __name__ == "__main__":
    main()
